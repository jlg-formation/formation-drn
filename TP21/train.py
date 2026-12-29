"""Entraîne un GAN (DCGAN) sur MNIST : un générateur fabrique des chiffres à partir d'un bruit,
un discriminateur apprend à distinguer les vrais chiffres des faux.

Exporte le générateur en PyTorch (.pt) et en ONNX, et prépare les données de convergence
du site (grilles d'images par époque et courbes de pertes) dans TP21/web/public/convergence.

Lancement : mise run tp21:train
Reprise   : mise run tp21:reprendre
"""

import argparse
import copy
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

SEED = 42
NB_LATENT = 2               # dimension du bruit z : 2 pour pouvoir visualiser l'espace latent sur le site
NB_EXEMPLES_GRILLE = 64     # grille 8 × 8 sauvegardée à chaque époque
LABEL_REEL = 0.9            # lissage des étiquettes : la cible des vrais chiffres vaut 0,9 et non 1

RACINE = Path(__file__).resolve().parent.parent
DATASETS_DIR = RACINE / 'datasets'
TP_DIR = RACINE / 'TP21'
MODELES_DIR = TP_DIR / 'models'
MODELE_ONNX = MODELES_DIR / 'generateur-gan.onnx'
MODELE_PT = MODELES_DIR / 'generateur-gan.pt'
CHECKPOINT = MODELES_DIR / 'checkpoint.pt'
WEB_CONVERGENCE_DIR = TP_DIR / 'web' / 'public' / 'convergence'

log = logging.getLogger('tp21')


def lire_arguments():
    parseur = argparse.ArgumentParser(description="Entraîne le GAN sur MNIST et exporte le générateur.")
    parseur.add_argument('--epochs', type=int, default=30,
                         help="nombre d'époques à faire ; avec --resume, nombre d'époques supplémentaires")
    parseur.add_argument('--batch-size', type=int, default=128)
    parseur.add_argument('--lr', type=float, default=2e-4)
    parseur.add_argument('--resume', action='store_true',
                         help='reprend depuis checkpoint.pt')
    return parseur.parse_args()


class Generateur(nn.Module):
    """Transforme un bruit de dimension NB_LATENT en image 1 × 28 × 28, valeurs dans [-1, 1]."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(NB_LATENT, 128 * 7 * 7, bias=False),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.ReLU(True),
        )
        self.convolutions = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),  # 7 × 7 → 14 × 14
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1),                # 14 × 14 → 28 × 28
            nn.Tanh(),
        )

    def forward(self, z):
        return self.convolutions(self.projection(z).reshape(-1, 128, 7, 7))


class Discriminateur(nn.Module):
    """Renvoie un score (logit) par image : positif pour un vrai chiffre, négatif pour un faux."""

    def __init__(self):
        super().__init__()
        self.reseau = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),                          # 28 × 28 → 14 × 14
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),            # 14 × 14 → 7 × 7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1),
        )

    def forward(self, x):
        return self.reseau(x).squeeze(1)


def initialiser_poids(reseau):
    """Initialisation recommandée pour DCGAN : poids tirés selon N(0, 0.02)."""
    for module in reseau.modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            nn.init.normal_(module.weight, 0.0, 0.02)
        elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.normal_(module.weight, 1.0, 0.02)
            nn.init.zeros_(module.bias)


def creer_loader(batch_size):
    log.info('Chargement du MNIST depuis %s (téléchargé si absent)', DATASETS_DIR)
    # Pixels ramenés dans [-1, 1] pour correspondre à la sortie tanh du générateur.
    transformation = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    mnist = datasets.MNIST(DATASETS_DIR, train=True, download=True, transform=transformation)
    return DataLoader(mnist, batch_size=batch_size, shuffle=True, drop_last=True)


def sauver_grille(generateur, z_fixe, numero, device):
    """Grille d'images générées avec un bruit fixe : on voit ainsi l'évolution au fil des époques."""
    WEB_CONVERGENCE_DIR.mkdir(parents=True, exist_ok=True)
    generateur.eval()
    with torch.no_grad():
        images = generateur(z_fixe.to(device)).cpu()
    generateur.train()
    save_image((images + 1) / 2, WEB_CONVERGENCE_DIR / f'epoque-{numero:02d}.png', nrow=8, padding=2)


def sauver_pertes(historique):
    WEB_CONVERGENCE_DIR.mkdir(parents=True, exist_ok=True)
    (WEB_CONVERGENCE_DIR / 'pertes.json').write_text(
        json.dumps({'epoques': historique}, indent=2), encoding='utf-8'
    )


def sauvegarder_checkpoint(generateur, discriminateur, opt_g, opt_d, epoque, historique):
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    temporaire = CHECKPOINT.with_suffix('.pt.tmp')
    torch.save({
        'generateur': generateur.state_dict(),
        'discriminateur': discriminateur.state_dict(),
        'optimiseur_generateur': opt_g.state_dict(),
        'optimiseur_discriminateur': opt_d.state_dict(),
        'epoque': epoque,
        'historique': historique,
    }, temporaire)
    os.replace(temporaire, CHECKPOINT)
    log.info("Checkpoint sauvegardé dans %s (après l'époque %d)", CHECKPOINT, epoque)


def charger_checkpoint(generateur, discriminateur, opt_g, opt_d, device):
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f'Aucun checkpoint à reprendre : {CHECKPOINT}')
    donnees = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    generateur.load_state_dict(donnees['generateur'])
    discriminateur.load_state_dict(donnees['discriminateur'])
    opt_g.load_state_dict(donnees['optimiseur_generateur'])
    opt_d.load_state_dict(donnees['optimiseur_discriminateur'])
    log.info('Checkpoint repris : %s (époque %d)', CHECKPOINT, donnees['epoque'])
    return donnees['epoque'], donnees['historique']


def entrainer(generateur, discriminateur, loader, args, device, z_fixe, epoque_depart, historique,
              opt_g, opt_d):
    critere = nn.BCEWithLogitsLoss()
    log.info(
        'Entraînement : %d époques (%d déjà faites), %d lots de %d, lr %g, Adam betas (0.5, 0.999)',
        args.epochs, epoque_depart, len(loader), args.batch_size, args.lr,
    )

    for epoch in range(1, args.epochs + 1):
        epoque_globale = epoque_depart + epoch
        debut = time.perf_counter()
        somme_d, somme_g, nb_images = 0.0, 0.0, 0
        for numero_lot, (reels, _) in enumerate(loader, start=1):
            reels = reels.to(device)
            n = reels.size(0)
            faux = generateur(torch.randn(n, NB_LATENT, device=device))

            # 1. Discriminateur : vrais chiffres vers 1 (lissé), faux chiffres vers 0.
            perte_d = (
                critere(discriminateur(reels), torch.full((n,), LABEL_REEL, device=device))
                + critere(discriminateur(faux.detach()), torch.zeros(n, device=device))
            )
            opt_d.zero_grad()
            perte_d.backward()
            opt_d.step()

            # 2. Générateur : tromper le discriminateur, c'est-à-dire faire viser 1 à ses faux chiffres.
            perte_g = critere(discriminateur(faux), torch.ones(n, device=device))
            opt_g.zero_grad()
            perte_g.backward()
            opt_g.step()

            somme_d += perte_d.item() * n
            somme_g += perte_g.item() * n
            nb_images += n
            if numero_lot % 100 == 0:
                log.info('  époque %d, lot %d/%d, perte D %.3f, perte G %.3f',
                         epoch, numero_lot, len(loader), perte_d.item(), perte_g.item())

        historique.append({
            'numero': epoque_globale,
            'perte_discriminateur': somme_d / nb_images,
            'perte_generateur': somme_g / nb_images,
        })
        log.info('Époque %2d/%d | perte D %.3f | perte G %.3f | temps %.1f s',
                 epoque_globale, epoque_depart + args.epochs,
                 historique[-1]['perte_discriminateur'], historique[-1]['perte_generateur'],
                 time.perf_counter() - debut)
        sauver_grille(generateur, z_fixe, epoque_globale, device)
        sauver_pertes(historique)
        sauvegarder_checkpoint(generateur, discriminateur, opt_g, opt_d, epoque_globale, historique)


def exporter_pt(generateur):
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(generateur.state_dict(), MODELE_PT)
    log.info('Poids PyTorch du générateur exportés dans %s', MODELE_PT)


def exporter_onnx(generateur):
    """Exporte le générateur (entrée 'bruit', sortie 'image') et vérifie l'export."""
    log.info('Export ONNX (opset 18, batch dynamique) vers %s', MODELE_ONNX)
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    temporaire = MODELE_ONNX.with_suffix('.onnx.tmp')
    modele_cpu = copy.deepcopy(generateur).cpu().eval()
    exemple = torch.zeros(1, NB_LATENT)
    torch.onnx.export(
        modele_cpu,
        (exemple,),
        str(temporaire),
        input_names=['bruit'],
        output_names=['image'],
        dynamic_shapes={'z': {0: torch.export.Dim('batch')}},
        # L'exporteur dynamo ne sait produire que l'opset 18.
        opset_version=18,
        dynamo=True,
    )
    # L'exporteur range les poids dans un fichier .data séparé : on les réintègre pour garder un seul fichier.
    onnx.save(onnx.load(str(temporaire)), str(temporaire))
    temporaire.with_name(temporaire.name + '.data').unlink(missing_ok=True)
    onnx.checker.check_model(str(temporaire))

    # Vérification : PyTorch et ONNX doivent donner les mêmes images.
    bruits = np.random.default_rng(SEED).standard_normal((4, NB_LATENT)).astype(np.float32)
    image_onnx = ReferenceEvaluator(str(temporaire)).run(None, {'bruit': bruits})[0]
    with torch.no_grad():
        image_torch = modele_cpu(torch.from_numpy(bruits)).numpy()
    ecart = float(np.abs(image_onnx - image_torch).max())
    if ecart > 1e-4:
        raise RuntimeError(f'Export ONNX incohérent avec PyTorch (écart max {ecart}).')

    os.replace(temporaire, MODELE_ONNX)
    log.info('Modèle ONNX exporté : %s (%.2f Mo, écart PyTorch/ONNX %.2e)',
             MODELE_ONNX, MODELE_ONNX.stat().st_size / 1e6, ecart)


def configurer_logs():
    # Les messages contiennent des accents : la sortie doit être en UTF-8, même sur une console Windows.
    sys.stdout.reconfigure(encoding='utf-8')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-5s | %(message)s',
        datefmt='%H:%M:%S',
    )


def main():
    configurer_logs()
    args = lire_arguments()
    log.info('Lancement de train.py avec les arguments : %s', vars(args))
    torch.manual_seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info('Device : %s, PyTorch %s, ONNX %s', device, torch.__version__, onnx.__version__)

    loader = creer_loader(args.batch_size)
    generateur = Generateur().to(device)
    discriminateur = Discriminateur().to(device)
    initialiser_poids(generateur)
    initialiser_poids(discriminateur)
    opt_g = torch.optim.Adam(generateur.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminateur.parameters(), lr=args.lr, betas=(0.5, 0.999))

    # Même bruit à chaque grille : les images d'une époque à l'autre restent comparables.
    z_fixe = torch.randn(NB_EXEMPLES_GRILLE, NB_LATENT, generator=torch.Generator().manual_seed(SEED))

    if args.resume:
        epoque_depart, historique = charger_checkpoint(generateur, discriminateur, opt_g, opt_d, device)
    else:
        epoque_depart = 0
        historique = [{'numero': 0, 'perte_discriminateur': None, 'perte_generateur': None}]
        for ancienne in WEB_CONVERGENCE_DIR.glob('epoque-*.png'):
            ancienne.unlink()
        sauver_grille(generateur, z_fixe, 0, device)
        sauver_pertes(historique)

    entrainer(generateur, discriminateur, loader, args, device, z_fixe, epoque_depart, historique,
              opt_g, opt_d)

    exporter_pt(generateur)
    exporter_onnx(generateur)
    log.info('Terminé.')


if __name__ == '__main__':
    main()
