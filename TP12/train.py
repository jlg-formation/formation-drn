"""Entraîne un CNN sur CIFAR-10, exporte le modèle au format ONNX et prépare des exemples pour le site du TP12.

Lancement : mise run tp12:train
"""

import argparse
import copy
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42
NB_VALIDATION = 5000

RACINE = Path(__file__).resolve().parent.parent
DATASETS_DIR = RACINE / 'datasets'
TP_DIR = RACINE / 'TP12'
MODELES_DIR = TP_DIR / 'models'
MODELE_ONNX = MODELES_DIR / 'cnn_cifar10.onnx'
CHECKPOINT = MODELES_DIR / 'checkpoint.pt'
EXEMPLES_DIR = TP_DIR / 'web' / 'public' / 'samples'

CLASSES = ('avion', 'automobile', 'oiseau', 'chat', 'cerf', 'chien', 'grenouille', 'cheval', 'bateau', 'camion')
# Statistiques de CIFAR-10 par canal (RVB), utilisées aussi par le site web.
MOYENNE = (0.4914, 0.4822, 0.4465)
ECART_TYPE = (0.2470, 0.2435, 0.2616)
NB_LOTS_ENTRE_LOGS = 100
NB_IMAGES_QUICK = 5

log = logging.getLogger('tp12')


def lire_arguments():
    parseur = argparse.ArgumentParser(description="Entraîne le CNN CIFAR-10 et exporte le modèle ONNX.")
    parseur.add_argument('--epochs', type=int, default=5)
    parseur.add_argument('--batch-size', type=int, default=128)
    parseur.add_argument('--max-lr', type=float, default=3e-3)
    parseur.add_argument('--quick', action='store_true', help='test rapide : 1 époque sur 5 images par jeu')
    parseur.add_argument('--resume', action='store_true',
                         help='reprend depuis checkpoint.pt ; --epochs donne alors le nombre d\'époques supplémentaires')
    return parseur.parse_args()


def creer_loaders(batch_size, quick=False):
    # L'augmentation (recadrage aléatoire et miroir horizontal) ne s'applique qu'à l'entraînement.
    transform_entrainement = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE, ECART_TYPE),
    ])
    transform_evaluation = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MOYENNE, ECART_TYPE),
    ])

    log.info('Chargement de CIFAR-10 depuis %s (téléchargé si absent)', DATASETS_DIR)
    train_aug = datasets.CIFAR10(DATASETS_DIR, train=True, download=True, transform=transform_entrainement)
    train_eval = datasets.CIFAR10(DATASETS_DIR, train=True, download=True, transform=transform_evaluation)
    test_set = datasets.CIFAR10(DATASETS_DIR, train=False, download=True, transform=transform_evaluation)

    indices = torch.randperm(len(train_aug), generator=torch.Generator().manual_seed(SEED)).tolist()
    train_set = Subset(train_aug, indices[NB_VALIDATION:])
    val_set = Subset(train_eval, indices[:NB_VALIDATION])
    if quick:
        train_set = Subset(train_set, range(NB_IMAGES_QUICK))
        val_set = Subset(val_set, range(NB_IMAGES_QUICK))
        test_set = Subset(test_set, range(NB_IMAGES_QUICK))
        log.info('Mode quick : %d images par jeu', NB_IMAGES_QUICK)
    log.info(
        'Jeux de données : entraînement %d, validation %d, test %d images',
        len(train_set), len(val_set), len(test_set),
    )

    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=1000),
        DataLoader(test_set, batch_size=1000),
        len(train_set),
    )


def bloc_convolutif(entree, sortie):
    return nn.Sequential(
        nn.Conv2d(entree, sortie, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(sortie),
        nn.ReLU(),
        nn.Conv2d(sortie, sortie, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(sortie),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.extracteur = nn.Sequential(
            bloc_convolutif(3, 64),     # 32×32 → 16×16
            bloc_convolutif(64, 128),   # 16×16 → 8×8
            bloc_convolutif(128, 256),  # 8×8 → 4×4
        )
        self.classifieur = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifieur(self.extracteur(x))


def evaluer(model, loader, criterion, device):
    model.eval()
    somme_loss, correct = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            somme_loss += criterion(logits, labels).item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
    return somme_loss / len(loader.dataset), correct / len(loader.dataset)


def charger_checkpoint(model, optimizer, device):
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f'Aucun checkpoint à reprendre : {CHECKPOINT}. Lance d\'abord un entraînement sans --resume.')
    checkpoint = torch.load(CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    log.info(
        'Reprise depuis %s : %d époques déjà faites, meilleure accuracy de validation %.2f%%',
        CHECKPOINT, checkpoint['epoques'], checkpoint['meilleure_val_acc'] * 100,
    )
    return checkpoint['epoques'], checkpoint['meilleure_val_acc'], checkpoint['meilleur_etat']


def sauvegarder_checkpoint(model, optimizer, epoques, meilleure_val_acc, meilleur_etat):
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'epoques': epoques,
        'meilleure_val_acc': meilleure_val_acc,
        'meilleur_etat': meilleur_etat,
    }, CHECKPOINT)
    log.info('Checkpoint sauvegardé dans %s (après l\'époque %d)', CHECKPOINT, epoques)


def entrainer(model, train_loader, val_loader, nb_train, args, device):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=5e-4)
    meilleure_val_acc, meilleur_etat, epoques_deja_faites = 0.0, None, 0
    if args.resume:
        epoques_deja_faites, meilleure_val_acc, meilleur_etat = charger_checkpoint(model, optimizer, device)
    # Un nouveau cycle OneCycle est lancé sur les époques demandées, même en reprise.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.max_lr, total_steps=args.epochs * len(train_loader)
    )

    log.info(
        'Entraînement : %d époques (%d déjà faites), %d lots de %d, lr max %g (OneCycle), AdamW wd=5e-4, label smoothing 0.1',
        args.epochs, epoques_deja_faites, len(train_loader), args.batch_size, args.max_lr,
    )
    for epoch in range(1, args.epochs + 1):
        epoque_globale = epoques_deja_faites + epoch
        debut = time.perf_counter()
        model.train()
        somme_loss, correct = 0.0, 0
        for numero_lot, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            somme_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            if numero_lot % NB_LOTS_ENTRE_LOGS == 0:
                log.info(
                    '  époque %d, lot %d/%d, loss %.4f, lr %.2e',
                    epoch, numero_lot, len(train_loader), loss.item(), scheduler.get_last_lr()[0],
                )

        train_loss, train_acc = somme_loss / nb_train, correct / nb_train
        log.info('Évaluation sur la validation (époque %d)...', epoch)
        val_loss, val_acc = evaluer(model, val_loader, criterion, device)
        if val_acc > meilleure_val_acc:
            meilleure_val_acc = val_acc
            meilleur_etat = copy.deepcopy(model.state_dict())
            etat_meilleur = ' (meilleur jusqu\'ici)'
        else:
            etat_meilleur = ''

        log.info(
            'Époque %2d/%d | train loss %.4f, acc %.2f%% | val loss %.4f, acc %.2f%%%s | temps %.1f s',
            epoque_globale, epoques_deja_faites + args.epochs, train_loss, train_acc * 100, val_loss, val_acc * 100,
            etat_meilleur, time.perf_counter() - debut,
        )
        sauvegarder_checkpoint(model, optimizer, epoque_globale, meilleure_val_acc, meilleur_etat)

    model.load_state_dict(meilleur_etat)
    log.info('Meilleure accuracy de validation : %.2f%% (poids restaurés)', meilleure_val_acc * 100)


def exporter_onnx(model):
    log.info('Export ONNX (opset 18, batch dynamique) vers %s', MODELE_ONNX)
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    model_cpu = copy.deepcopy(model).cpu().eval()
    exemple = torch.zeros(1, 3, 32, 32)
    torch.onnx.export(
        model_cpu,
        (exemple,),
        MODELE_ONNX,
        input_names=['image'],
        output_names=['logits'],
        dynamic_shapes={'x': {0: torch.export.Dim('batch')}},
        # L'exporteur dynamo ne sait produire que l'opset 18 : demander 17 déclenche des avertissements de conversion.
        opset_version=18,
        dynamo=True,
    )
    # L'exporteur range les poids dans un fichier .data séparé : on les réintègre pour garder un seul fichier,
    # que le site web sait charger tel quel.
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


def exporter_exemples(test_brut):
    # Un exemple du jeu de test par classe, tiré au hasard avec la graine fixée.
    log.info('Écriture des exemples pour le site dans %s', EXEMPLES_DIR)
    EXEMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for ancien in EXEMPLES_DIR.glob('*.png'):
        ancien.unlink()

    rng = random.Random(SEED)
    exemples = []
    for classe, nom in enumerate(CLASSES):
        index = rng.choice([i for i, cible in enumerate(test_brut.targets) if cible == classe])
        fichier = f'{classe:02d}-{nom}.png'
        Image.fromarray(test_brut.data[index]).save(EXEMPLES_DIR / fichier)
        exemples.append({'file': fichier, 'label': classe, 'name': nom})

    (EXEMPLES_DIR / 'samples.json').write_text(json.dumps(exemples, ensure_ascii=False, indent=2), encoding='utf-8')
    log.info('%d exemples et samples.json écrits', len(exemples))


def configurer_logs():
    # L'exporteur ONNX affiche des emoji : la sortie doit être en UTF-8, même sur une console Windows.
    sys.stdout.reconfigure(encoding='utf-8')
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)-5s | %(message)s',
        datefmt='%H:%M:%S',
    )


def main():
    configurer_logs()
    args = lire_arguments()
    if args.quick:
        args.epochs = 1
    log.info('Lancement de train.py avec les arguments : %s', vars(args))
    log.info('Graine fixée à %d (random, numpy, torch)', SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        log.info('Device : cuda (%s)', torch.cuda.get_device_name(device))
    else:
        log.info('Device : cpu (CUDA indisponible, l\'entraînement sera lent)')
    log.info('PyTorch %s, ONNX %s', torch.__version__, onnx.__version__)

    train_loader, val_loader, test_loader, nb_train = creer_loaders(args.batch_size, args.quick)
    model = CNN().to(device)
    nb_parametres = sum(p.numel() for p in model.parameters())
    log.info('Modèle CNN créé : %d paramètres entraînables', nb_parametres)
    entrainer(model, train_loader, val_loader, nb_train, args, device)

    log.info('Évaluation sur le jeu de test...')
    _, test_acc = evaluer(model, test_loader, nn.CrossEntropyLoss(), device)
    log.info('Accuracy sur le jeu de test : %.2f%%', test_acc * 100)

    exporter_onnx(model)
    images, _ = next(iter(test_loader))
    verifier_onnx(model, images[:8], device)

    exporter_exemples(datasets.CIFAR10(DATASETS_DIR, train=False))
    log.info('Terminé.')


if __name__ == '__main__':
    main()
