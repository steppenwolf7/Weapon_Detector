# prepare_dataset.py
"""
Przygotowuje Kaggle Weapon Detection Dataset dla YOLOv8
Uruchom: python prepare_dataset.py
"""

import os
import shutil
from pathlib import Path
import yaml
import random

print("="*60)
print("PRZYGOTOWANIE KAGGLE WEAPON DATASET DLA YOLOv8")
print("="*60)

# Ścieżki
raw_dataset = Path('dataset_raw')
output_dataset = Path('dataset')

# Sprawdź czy dataset został pobrany
if not raw_dataset.exists():
    print(f"\n✗ Folder {raw_dataset} nie istnieje!")
    print("\nCzy dataset został już wypakowany?")
    print("Sprawdź obecne foldery:")
    for item in Path('.').iterdir():
        if item.is_dir():
            print(f"  - {item}")
    
    alt_path = input("\nPodaj ścieżkę do wypakowanego datasetu (lub Enter aby wyjść): ").strip()
    if alt_path:
        raw_dataset = Path(alt_path)
        if not raw_dataset.exists():
            print(f"✗ {raw_dataset} nie istnieje. Kończę.")
            exit(1)
    else:
        exit(1)

print(f"✓ Znaleziono dataset: {raw_dataset}")

# Sprawdź strukturę
print("\nStruktura datasetu:")
for item in raw_dataset.rglob('*'):
    if item.is_dir():
        file_count = len(list(item.iterdir()))
        print(f"  {item.relative_to(raw_dataset)}: {file_count} plików")

# Znajdź foldery z obrazami i labelami
print("\n[1/5] Szukam folderów z danymi...")

# Możliwe lokalizacje (dataset może mieć różne struktury)
possible_paths = [
    raw_dataset,
    raw_dataset / 'weapon-detection-dataset-for-yolov3',
    raw_dataset / 'Weapon Detection Dataset for YOLOv3',
]

images_folder = None
labels_folder = None

for base_path in possible_paths:
    if not base_path.exists():
        continue
    
    # Szukaj folderów images/labels
    for folder in base_path.rglob('*'):
        if folder.is_dir():
            folder_name = folder.name.lower()
            if 'image' in folder_name and images_folder is None:
                images_folder = folder
                print(f"✓ Znaleziono obrazy: {folder.relative_to(raw_dataset)}")
            if 'label' in folder_name and labels_folder is None:
                labels_folder = folder
                print(f"✓ Znaleziono etykiety: {folder.relative_to(raw_dataset)}")

if not images_folder or not labels_folder:
    print("\n✗ Nie mogę znaleźć folderów images/labels")
    print("\nSprawdź strukturę ręcznie:")
    print(f"Dataset znajduje się w: {raw_dataset}")
    
    manual_images = input("Podaj ścieżkę do foldera z obrazami: ").strip()
    manual_labels = input("Podaj ścieżkę do foldera z etykietami: ").strip()
    
    images_folder = Path(manual_images)
    labels_folder = Path(manual_labels)

# Znajdź pliki
image_files = list(images_folder.glob('*.jpg')) + list(images_folder.glob('*.png'))
label_files = list(labels_folder.glob('*.txt'))

print(f"\n✓ Znaleziono {len(image_files)} obrazów")
print(f"✓ Znaleziono {len(label_files)} etykiet")

if len(image_files) == 0:
    print("✗ Brak obrazów! Sprawdź ścieżki.")
    exit(1)

# Sparuj obrazy z etykietami
print("\n[2/5] Parowanie obrazów z etykietami...")
paired_data = []

for img_path in image_files:
    # Szukaj odpowiadającej etykiety
    label_name = img_path.stem + '.txt'
    label_path = labels_folder / label_name
    
    if label_path.exists():
        paired_data.append((img_path, label_path))

print(f"✓ Sparowano {len(paired_data)} par (obraz + etykieta)")

if len(paired_data) == 0:
    print("✗ Nie znaleziono par! Nazwy plików nie pasują.")
    print("\nPrzykład:")
    print(f"  Obraz: {image_files[0].name}")
    print(f"  Szukam: {image_files[0].stem}.txt")
    exit(1)

# Podział na train/val/test
print("\n[3/5] Dzielę na train/val/test...")
random.shuffle(paired_data)

total = len(paired_data)
train_size = int(0.7 * total)
val_size = int(0.15 * total)

train_data = paired_data[:train_size]
val_data = paired_data[train_size:train_size+val_size]
test_data = paired_data[train_size+val_size:]

print(f"✓ Train: {len(train_data)} ({len(train_data)/total*100:.1f}%)")
print(f"✓ Val: {len(val_data)} ({len(val_data)/total*100:.1f}%)")
print(f"✓ Test: {len(test_data)} ({len(test_data)/total*100:.1f}%)")

# Stwórz strukturę YOLOv8
print("\n[4/5] Tworzę strukturę YOLOv8...")
splits = {
    'train': train_data,
    'val': val_data,
    'test': test_data
}

for split_name, split_data in splits.items():
    # Foldery
    img_dir = output_dataset / 'images' / split_name
    lbl_dir = output_dataset / 'labels' / split_name
    
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    
    # Kopiuj pliki
    print(f"  Kopiuję {split_name}...", end=' ')
    for img_path, lbl_path in split_data:
        # Kopiuj obraz
        shutil.copy2(img_path, img_dir / img_path.name)
        # Kopiuj etykietę
        shutil.copy2(lbl_path, lbl_dir / lbl_path.name)
    
    print("✓")

# Sprawdź klasy w datasecie
print("\n[5/5] Analizuję klasy...")
classes_found = set()

for _, lbl_path in paired_data[:100]:  # Sprawdź pierwsze 100
    try:
        with open(lbl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0])
                    classes_found.add(class_id)
    except:
        pass

print(f"✓ Znalezione klasy ID: {sorted(classes_found)}")

# Stwórz data.yaml
# Typowe klasy w weapon datasets:
# 0: pistol/gun, 1: rifle, 2: knife, etc.
# Dostosuj jeśli wiesz dokładnie jakie są klasy

class_names = {
    0: 'pistol',
    1: 'rifle', 
    2: 'knife'
}

# Jeśli są inne klasy, dodaj je
for cls_id in classes_found:
    if cls_id not in class_names:
        class_names[cls_id] = f'weapon_{cls_id}'

yaml_content = f"""# Kaggle Weapon Detection Dataset
# Dataset: https://www.kaggle.com/datasets/syedwajeeh19/weapon-detection-dataset-for-yolov3

path: {output_dataset.absolute()}
train: images/train
val: images/val
test: images/test

# Klasy
names:
"""

for cls_id in sorted(class_names.keys()):
    yaml_content += f"  {cls_id}: {class_names[cls_id]}\n"

yaml_content += f"\n# Liczba klas\nnc: {len(class_names)}\n"

# Zapisz YAML
yaml_path = output_dataset / 'data.yaml'
with open(yaml_path, 'w') as f:
    f.write(yaml_content)

print(f"✓ Utworzono {yaml_path}")

# Pokaż statystyki
print("\n" + "="*60)
print("GOTOWE! Dataset przygotowany.")
print("="*60)
print(f"\nLokalizacja: {output_dataset.absolute()}")
print(f"Config: {yaml_path}")
print(f"\nStatystyki:")
print(f"  Obrazów train: {len(train_data)}")
print(f"  Obrazów val: {len(val_data)}")
print(f"  Obrazów test: {len(test_data)}")
print(f"  Razem: {total}")
print(f"\nKlasy:")
for cls_id, cls_name in sorted(class_names.items()):
    print(f"  {cls_id}: {cls_name}")

# Pokaż przykładową etykietę
print("\nPrzykładowa etykieta (format YOLO):")
example_label = train_data[0][1]
with open(example_label, 'r') as f:
    lines = f.readlines()[:3]  # Pierwsze 3 linie
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            cls_id = int(parts[0])
            print(f"  Klasa {cls_id} ({class_names.get(cls_id, 'unknown')}): {line.strip()}")

print("\n" + "="*60)
print("NASTĘPNY KROK:")
print("="*60)
print(f"python train_weapon_detector.py")
print("\nAlbo edytuj train_weapon_detector.py i zmień:")
print(f"  data='{yaml_path}'")
print("="*60)