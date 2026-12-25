"""Entraîne un CNN de segmentation sur des images MNIST synthétiques, exporte le modèle en PyTorch (.pt) et en ONNX.

Lancement : mise run tp13:train
"""

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

SEED = 42
TAILLE = 64              # les images synthétiques font TAILLE × TAILLE pixels
TAILLE_CHIFFRE = 28      # taille d'une image MNIST
NB_CLASSES = 11          # 0 = fond, 1 à 10 = chiffres 0 à 9
NB_TRAIN = 5000
NB_VALIDATION = 1000
NB_TEST = 1000
NB_LOTS_ENTRE_LOGS = 50
NB_SCENES_WEB = 10                # scènes de test livrées au site, avec leur masque réel
NB_CHIFFRES_PAR_CLASSE = 100      # chiffres MNIST livrés au site pour générer des scènes
CLASSES_MASQUE = ['fond', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']

RACINE = Path(__file__).resolve().parent.parent
DATASETS_DIR = RACINE / 'datasets'
TP_DIR = RACINE / 'TP13'
MODELES_DIR = TP_DIR / 'models'
MODELE_ONNX = MODELES_DIR / 'cnn_segmentation.onnx'
MODELE_PT = MODELES_DIR / 'cnn_segmentation.pt'
CHECKPOINT = MODELES_DIR / 'checkpoint.pt'
WEB_SAMPLES_DIR = TP_DIR / 'web' / 'public' / 'samples'

log = logging.getLogger('tp13')


def lire_arguments():
    parseur = argparse.ArgumentParser(description="Entraîne le CNN de segmentation et exporte le modèle.")
    parseur.add_argument('--epochs', type=int, default=20)
    parseur.add_argument('--batch-size', type=int, default=32)
    parseur.add_argument('--max-lr', type=float, default=3e-3)
    parseur.add_argument('--resume', action='store_true',
                         help='reprend depuis checkpoint.pt ; --epochs donne alors le nombre d\'époques supplémentaires')
    return parseur.parse_args()


def generer_images(images_mnist, labels_mnist, nb, rng):
    """Colle de 1 à 3 chiffres sur un fond noir. Le dernier chiffre collé est au-dessus des autres."""
    images = np.zeros((nb, TAILLE, TAILLE), dtype=np.float32)
    masques = np.zeros((nb, TAILLE, TAILLE), dtype=np.uint8)
    for i in range(nb):
        for _ in range(rng.integers(1, 4)):
            index = rng.integers(len(images_mnist))
            y, x = rng.integers(0, TAILLE - TAILLE_CHIFFRE + 1, size=2)
            chiffre = images_mnist[index].astype(np.float32) / 255
            pixels = chiffre > 0.5
            images[i, y:y + TAILLE_CHIFFRE, x:x + TAILLE_CHIFFRE][pixels] = chiffre[pixels]
            masques[i, y:y + TAILLE_CHIFFRE, x:x + TAILLE_CHIFFRE][pixels] = labels_mnist[index] + 1
    return TensorDataset(torch.from_numpy(images).unsqueeze(1), torch.from_numpy(masques))


def creer_loaders(batch_size):
    log.info('Chargement du MNIST depuis %s (téléchargé si absent)', DATASETS_DIR)
    mnist_train = datasets.MNIST(DATASETS_DIR, train=True, download=True)
    mnist_test = datasets.MNIST(DATASETS_DIR, train=False, download=True)
    train_x, train_y = mnist_train.data.numpy(), mnist_train.targets.numpy()
    test_x, test_y = mnist_test.data.numpy(), mnist_test.targets.numpy()

    # La validation et le test viennent de moitiés différentes du MNIST test : pas de chiffre commun.
    moitie = len(test_x) // 2
    rng = np.random.default_rng(SEED)
    train_set = generer_images(train_x, train_y, NB_TRAIN, rng)
    val_set = generer_images(test_x[:moitie], test_y[:moitie], NB_VALIDATION, rng)
    test_set = generer_images(test_x[moitie:], test_y[moitie:], NB_TEST, rng)
    log.info(
        'Jeux synthétiques : entraînement %d, validation %d, test %d images de %dx%d',
        len(train_set), len(val_set), len(test_set), TAILLE, TAILLE,
    )

    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=256),
        DataLoader(test_set, batch_size=256),
        test_set,
    )


def exporter_web(test_set):
    """Écrit les données du site : des scènes de test avec leur masque réel, et des chiffres MNIST
    pour que le site génère ses propres scènes."""
    log.info('Écriture des données du site dans %s', WEB_SAMPLES_DIR)
    WEB_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    images, masques = test_set.tensors
    scenes = [
        {
            'image': (images[i, 0] * 255).round().to(torch.uint8).flatten().tolist(),
            'masque': masques[i].flatten().tolist(),
        }
        for i in range(NB_SCENES_WEB)
    ]
    donnees_scenes = {'taille': TAILLE, 'classes': CLASSES_MASQUE, 'scenes': scenes}
    (WEB_SAMPLES_DIR / 'scenes.json').write_text(json.dumps(donnees_scenes, separators=(',', ':')), encoding='utf-8')

    mnist = datasets.MNIST(DATASETS_DIR, train=False)
    chiffres_x, labels = mnist.data.numpy(), mnist.targets.numpy()
    rng = np.random.default_rng(SEED)
    index = np.concatenate([
        rng.choice(np.flatnonzero(labels == classe), NB_CHIFFRES_PAR_CLASSE, replace=False)
        for classe in range(10)
    ])
    # Les chiffres sont écrits en octets bruts (uint8, 28×28 par chiffre), dans l'ordre de labels.
    chiffres_x[index].tofile(WEB_SAMPLES_DIR / 'chiffres.bin')
    donnees_chiffres = {'taille': TAILLE_CHIFFRE, 'labels': labels[index].tolist()}
    (WEB_SAMPLES_DIR / 'chiffres.json').write_text(json.dumps(donnees_chiffres, separators=(',', ':')), encoding='utf-8')
    log.info('%d scènes et %d chiffres écrits', len(scenes), len(index))


class CNNSegmentation(nn.Module):
    """CNN entièrement convolutif : la résolution ne change jamais.

    Les convolutions dilatées élargissent le champ réceptif sans réduire l'image.
    """

    def __init__(self):
        super().__init__()
        couches = []
        entree = 1
        for dilatation in (1, 2, 4, 8, 16):
            couches += [
                nn.Conv2d(entree, 32, kernel_size=3, padding=dilatation, dilation=dilatation, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(),
            ]
            entree = 32
        # Convolution 1×1 : un score par classe et par pixel.
        couches.append(nn.Conv2d(32, NB_CLASSES, kernel_size=1))
        self.reseau = nn.Sequential(*couches)

    def forward(self, x):
        return self.reseau(x)


def evaluer(model, loader, criterion, device):
    """Renvoie la loss moyenne et la pixel accuracy."""
    model.eval()
    somme_loss, correct, nb_pixels = 0.0, 0, 0
    with torch.no_grad():
        for images, masques in loader:
            images, masques = images.to(device), masques.to(device).long()
            logits = model(images)
            somme_loss += criterion(logits, masques).item() * masques.numel()
            correct += (logits.argmax(dim=1) == masques).sum().item()
            nb_pixels += masques.numel()
    return somme_loss / nb_pixels, correct / nb_pixels


def charger_checkpoint(model, optimizer, device):
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f'Aucun checkpoint à reprendre : {CHECKPOINT}. Lance d\'abord un entraînement sans --resume.')
    checkpoint = torch.load(CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    log.info(
        'Reprise depuis %s : %d époques déjà faites, meilleure loss de validation %.4f',
        CHECKPOINT, checkpoint['epoques'], checkpoint['meilleure_val_loss'],
    )
    return checkpoint['epoques'], checkpoint['meilleure_val_loss'], checkpoint['meilleur_etat']


def sauvegarder_checkpoint(model, optimizer, epoques, meilleure_val_loss, meilleur_etat):
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoques': epoques,
        'meilleure_val_loss': meilleure_val_loss,
        'meilleur_etat': meilleur_etat,
    }, CHECKPOINT)
    log.info('Checkpoint sauvegardé dans %s (après l\'époque %d)', CHECKPOINT, epoques)


def entrainer(model, train_loader, val_loader, args, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=5e-4)
    meilleure_val_loss, meilleur_etat, epoques_deja_faites = float('inf'), None, 0
    if args.resume:
        epoques_deja_faites, meilleure_val_loss, meilleur_etat = charger_checkpoint(model, optimizer, device)
    # Un nouveau cycle OneCycle est lancé sur les époques demandées, même en reprise.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.max_lr, total_steps=args.epochs * len(train_loader)
    )

    log.info(
        'Entraînement : %d époques (%d déjà faites), %d lots de %d, lr max %g (OneCycle), AdamW wd=5e-4',
        args.epochs, epoques_deja_faites, len(train_loader), args.batch_size, args.max_lr,
    )
    for epoch in range(1, args.epochs + 1):
        epoque_globale = epoques_deja_faites + epoch
        debut = time.perf_counter()
        model.train()
        somme_loss, nb_pixels = 0.0, 0
        for numero_lot, (images, masques) in enumerate(train_loader, start=1):
            images, masques = images.to(device), masques.to(device).long()
            optimizer.zero_grad()
            loss = criterion(model(images), masques)
            loss.backward()
            optimizer.step()
            scheduler.step()

            somme_loss += loss.item() * masques.numel()
            nb_pixels += masques.numel()
            if numero_lot % NB_LOTS_ENTRE_LOGS == 0:
                log.info(
                    '  époque %d, lot %d/%d, loss %.4f, lr %.2e',
                    epoch, numero_lot, len(train_loader), loss.item(), scheduler.get_last_lr()[0],
                )

        train_loss = somme_loss / nb_pixels
        val_loss, val_acc = evaluer(model, val_loader, criterion, device)
        if val_loss < meilleure_val_loss:
            meilleure_val_loss = val_loss
            meilleur_etat = copy.deepcopy(model.state_dict())
            etat_meilleur = ' (meilleur jusqu\'ici)'
        else:
            etat_meilleur = ''

        log.info(
            'Époque %2d/%d | train loss %.4f | val loss %.4f, pixel acc %.2f%%%s | temps %.1f s',
            epoque_globale, epoques_deja_faites + args.epochs, train_loss, val_loss, val_acc * 100,
            etat_meilleur, time.perf_counter() - debut,
        )
        sauvegarder_checkpoint(model, optimizer, epoque_globale, meilleure_val_loss, meilleur_etat)

    model.load_state_dict(meilleur_etat)
    log.info('Meilleure loss de validation : %.4f (poids restaurés)', meilleure_val_loss)


def exporter_pt(model):
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODELE_PT)
    log.info('Poids PyTorch exportés dans %s', MODELE_PT)


def exporter_onnx(model):
    log.info('Export ONNX (opset 18, batch dynamique) vers %s', MODELE_ONNX)
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    model_cpu = copy.deepcopy(model).cpu().eval()
    exemple = torch.zeros(1, 1, TAILLE, TAILLE)
    torch.onnx.export(
        model_cpu,
        (exemple,),
        MODELE_ONNX,
        input_names=['image'],
        output_names=['masque'],
        dynamic_shapes={'x': {0: torch.export.Dim('batch')}},
        # L'exporteur dynamo ne sait produire que l'opset 18.
        opset_version=18,
        dynamo=True,
    )
    # L'exporteur range les poids dans un fichier .data séparé : on les réintègre pour garder un seul fichier.
    modele = onnx.load(str(MODELE_ONNX))
    onnx.save(modele, str(MODELE_ONNX))
    MODELE_ONNX.with_name(MODELE_ONNX.name + '.data').unlink(missing_ok=True)
    onnx.checker.check_model(onnx.load(str(MODELE_ONNX)))
    log.info('Modèle ONNX exporté et validé (%.2f Mo)', MODELE_ONNX.stat().st_size / 1e6)


def verifier_onnx(model, images, device):
    log.info('Comparaison PyTorch / ONNX Runtime de référence sur %d images', len(images))
    model.eval()
    with torch.no_grad():
        attendu = model(images.to(device)).cpu().numpy()
    sortie = ReferenceEvaluator(onnx.load(MODELE_ONNX)).run(None, {'image': images.numpy()})[0]
    log.info('Écart maximal PyTorch / ONNX : %.2e', np.abs(attendu - sortie).max())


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
    log.info('Device : %s', device)
    log.info('PyTorch %s, ONNX %s', torch.__version__, onnx.__version__)

    train_loader, val_loader, test_loader, test_set = creer_loaders(args.batch_size)
    model = CNNSegmentation().to(device)
    log.info('Modèle créé : %d paramètres entraînables', sum(p.numel() for p in model.parameters()))
    entrainer(model, train_loader, val_loader, args, device)

    log.info('Évaluation sur le jeu de test...')
    _, test_acc = evaluer(model, test_loader, nn.CrossEntropyLoss(), device)
    log.info('Pixel accuracy sur le jeu de test : %.2f%%', test_acc * 100)

    exporter_pt(model)
    exporter_onnx(model)
    images, _ = next(iter(test_loader))
    verifier_onnx(model, images[:4], device)
    exporter_web(test_set)
    log.info('Terminé.')


if __name__ == '__main__':
    main()
