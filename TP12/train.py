"""Entraîne un CNN sur CIFAR-10, exporte le modèle au format ONNX et prépare des exemples pour le site du TP12.

Lancement : mise run tp12:train
"""

import argparse
import copy
import json
import random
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
EXEMPLES_DIR = TP_DIR / 'web' / 'public' / 'samples'

CLASSES = ('avion', 'automobile', 'oiseau', 'chat', 'cerf', 'chien', 'grenouille', 'cheval', 'bateau', 'camion')
# Statistiques de CIFAR-10 par canal (RVB), utilisées aussi par le site web.
MOYENNE = (0.4914, 0.4822, 0.4465)
ECART_TYPE = (0.2470, 0.2435, 0.2616)


def lire_arguments():
    parseur = argparse.ArgumentParser(description="Entraîne le CNN CIFAR-10 et exporte le modèle ONNX.")
    parseur.add_argument('--epochs', type=int, default=3)
    parseur.add_argument('--batch-size', type=int, default=128)
    parseur.add_argument('--max-lr', type=float, default=3e-3)
    return parseur.parse_args()


def creer_loaders(batch_size):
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

    train_aug = datasets.CIFAR10(DATASETS_DIR, train=True, download=True, transform=transform_entrainement)
    train_eval = datasets.CIFAR10(DATASETS_DIR, train=True, download=True, transform=transform_evaluation)
    test_set = datasets.CIFAR10(DATASETS_DIR, train=False, download=True, transform=transform_evaluation)

    indices = torch.randperm(len(train_aug), generator=torch.Generator().manual_seed(SEED)).tolist()
    train_set = Subset(train_aug, indices[NB_VALIDATION:])
    val_set = Subset(train_eval, indices[:NB_VALIDATION])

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


def entrainer(model, train_loader, val_loader, nb_train, args, device):
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.max_lr, total_steps=args.epochs * len(train_loader)
    )

    meilleure_val_acc, meilleur_etat = 0.0, None
    for epoch in range(1, args.epochs + 1):
        debut = time.perf_counter()
        model.train()
        somme_loss, correct = 0.0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            somme_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()

        train_loss, train_acc = somme_loss / nb_train, correct / nb_train
        val_loss, val_acc = evaluer(model, val_loader, criterion, device)
        if val_acc > meilleure_val_acc:
            meilleure_val_acc = val_acc
            meilleur_etat = copy.deepcopy(model.state_dict())

        print(
            f'Époque {epoch:2d} | '
            f'train loss {train_loss:.4f}, acc {train_acc:.2%} | '
            f'val loss {val_loss:.4f}, acc {val_acc:.2%} | '
            f'temps {time.perf_counter() - debut:.1f} s'
        )

    model.load_state_dict(meilleur_etat)
    print(f'Meilleure accuracy de validation : {meilleure_val_acc:.2%}')


def exporter_onnx(model):
    MODELES_DIR.mkdir(parents=True, exist_ok=True)
    model_cpu = copy.deepcopy(model).cpu().eval()
    exemple = torch.zeros(1, 3, 32, 32)
    torch.onnx.export(
        model_cpu,
        exemple,
        MODELE_ONNX,
        input_names=['image'],
        output_names=['logits'],
        dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(MODELE_ONNX))
    print(f'Modèle ONNX exporté : {MODELE_ONNX}')


def verifier_onnx(model, images, device):
    model.eval()
    with torch.no_grad():
        attendu = model(images.to(device)).cpu().numpy()
    sortie = ReferenceEvaluator(onnx.load(MODELE_ONNX)).run(None, {'image': images.numpy()})[0]
    print(f'Écart maximal PyTorch / ONNX : {np.abs(attendu - sortie).max():.2e}')


def exporter_exemples(test_brut):
    # Un exemple du jeu de test par classe, tiré au hasard avec la graine fixée.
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
    print(f'Exemples écrits dans {EXEMPLES_DIR}')


def main():
    args = lire_arguments()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device : {device}')

    train_loader, val_loader, test_loader, nb_train = creer_loaders(args.batch_size)
    model = CNN().to(device)
    entrainer(model, train_loader, val_loader, nb_train, args, device)

    _, test_acc = evaluer(model, test_loader, nn.CrossEntropyLoss(), device)
    print(f'Accuracy sur le jeu de test : {test_acc:.2%}')

    exporter_onnx(model)
    images, _ = next(iter(test_loader))
    verifier_onnx(model, images[:8], device)

    exporter_exemples(datasets.CIFAR10(DATASETS_DIR, train=False))


if __name__ == '__main__':
    main()
