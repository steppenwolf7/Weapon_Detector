# train_kaggle_weapon.py
"""
Trening modelu na Kaggle Weapon Detection Dataset
Uruchom: python train_kaggle_weapon.py
"""

import torch
from ultralytics import YOLO
from pathlib import Path
import yaml

def main():
    print("="*60)
    print("WEAPON DETECTION - TRENING NA KAGGLE DATASET")
    print("="*60)

    # Sprawdź GPU
    print("\n[1/4] Sprawdzanie GPU...")
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA: {torch.version.cuda}")
        print(f"✓ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        device = 0
    else:
        print("⚠️  GPU niedostępne! Trening będzie BARDZO wolny.")
        response = input("Kontynuować na CPU? (y/n): ")
        if response.lower() != 'y':
            return
        device = 'cpu'

    # Sprawdź dataset
    print("\n[2/4] Sprawdzanie datasetu...")
    data_yaml = Path('dataset/data.yaml')

    if not data_yaml.exists():
        print(f"✗ Nie znaleziono {data_yaml}")
        print("\nCzy uruchomiłeś już prepare_dataset.py?")
        print("Uruchom najpierw: python prepare_dataset.py")
        return

    print(f"✓ Znaleziono config: {data_yaml}")

    # Wczytaj info o datasecie
    with open(data_yaml, 'r') as f:
        dataset_info = yaml.safe_load(f)

    print(f"\nInformacje o datasecie:")
    print(f"  Path: {dataset_info.get('path', 'unknown')}")
    print(f"  Klasy ({dataset_info.get('nc', 0)}):")
    for cls_id, cls_name in dataset_info.get('names', {}).items():
        print(f"    {cls_id}: {cls_name}")

    # Sprawdź czy foldery istnieją
    dataset_path = Path(dataset_info['path'])
    train_imgs = dataset_path / 'images' / 'train'
    val_imgs = dataset_path / 'images' / 'val'

    if not train_imgs.exists():
        print(f"\n✗ Folder train nie istnieje: {train_imgs}")
        return

    train_count = len(list(train_imgs.glob('*.jpg'))) + len(list(train_imgs.glob('*.png')))
    val_count = len(list(val_imgs.glob('*.jpg'))) + len(list(val_imgs.glob('*.png')))

    print(f"\n✓ Obrazów treningowych: {train_count}")
    print(f"✓ Obrazów walidacyjnych: {val_count}")

    if train_count == 0:
        print("✗ Brak obrazów treningowych!")
        return

    # Wybór modelu
    print("\n[3/4] Wybór modelu...")
    print("\nDostępne modele:")
    print("  n - YOLOv8 Nano   (najszybszy, ~3GB VRAM, 50-60 FPS)")
    print("  s - YOLOv8 Small  (balans, ~4GB VRAM, 35-45 FPS)")  
    print("  m - YOLOv8 Medium (dokładny, ~6GB VRAM, 25-30 FPS)")
    print("  l - YOLOv8 Large  (bardzo dokładny, ~8GB VRAM, 15-20 FPS)")

    model_size = input("\nWybierz rozmiar [n/s/m/l] (Enter = 's'): ").strip().lower()
    if model_size not in ['n', 's', 'm', 'l']:
        model_size = 's'
        print(f"Używam domyślnego: {model_size}")

    model_name = f'yolov8{model_size}.pt'
    print(f"✓ Wybrany model: {model_name}")

    # Załaduj model
    print(f"  Ładowanie pre-trenowanego modelu...")
    model = YOLO(model_name)
    print("✓ Model załadowany")

    # Parametry treningu (dostosowane do RTX 3060 Ti - 8GB VRAM)
    configs = {
        'n': {'batch': 32, 'imgsz': 640},
        's': {'batch': 16, 'imgsz': 640},
        'm': {'batch': 8, 'imgsz': 640},
        'l': {'batch': 4, 'imgsz': 640},
    }

    config = configs[model_size]
    batch_size = config['batch']
    img_size = config['imgsz']

    print(f"\nParametry treningu:")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}x{img_size}")
    print(f"  Epochs: 100 (z early stopping)")
    print(f"  Device: {'GPU' if device == 0 else 'CPU'}")
    print(f"  Mixed Precision: True (szybsze + mniej VRAM)")
    print(f"  Workers: 0 (Windows compatibility)")

    # Potwierdzenie
    print("\n" + "="*60)
    print("Gotowy do treningu!")
    print("="*60)
    print(f"Dataset: {train_count} obrazów")
    print(f"Model: {model_name}")
    print(f"Szacowany czas: ", end='')
    if model_size == 'n':
        print("30-60 minut")
    elif model_size == 's':
        print("60-90 minut")
    elif model_size == 'm':
        print("90-150 minut")
    else:
        print("150-240 minut")

    response = input("\nRozpocząć trening? (y/n): ")
    if response.lower() != 'y':
        print("Anulowano.")
        return

    # TRENING
    print("\n[4/4] Rozpoczynam trening...")
    print("="*60)
    print("Możesz monitorować postęp poniżej.")
    print("Ctrl+C aby przerwać (model zostanie zapisany)")
    print("="*60 + "\n")

    try:
        results = model.train(
            # Dataset
            data=str(data_yaml),
            
            # Trening
            epochs=100,
            patience=20,              # Early stopping po 20 epokach bez poprawy
            batch=batch_size,
            imgsz=img_size,
            
            # Optymalizacja
            optimizer='auto',
            lr0=0.01,                 # Learning rate początkowy
            lrf=0.01,                 # Learning rate końcowy
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            warmup_momentum=0.8,
            
            # Augmentacje
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.0,
            
            # System
            device=device,
            workers=0,                # WAŻNE: 0 dla Windows!
            project='weapon_detection',
            name='kaggle_exp',
            exist_ok=True,
            pretrained=True,
            
            # Mixed Precision (szybsze, mniej VRAM)
            amp=True,
            
            # Zapisywanie
            save=True,
            save_period=10,           # Checkpoint co 10 epok
            
            # Wizualizacja
            plots=True,
            verbose=True,
        )
        
        print("\n" + "="*60)
        print("✓ TRENING ZAKOŃCZONY POMYŚLNIE!")
        print("="*60)
        
        # Lokalizacja modelu
        best_model = Path('weapon_detection/kaggle_exp/weights/best.pt')
        last_model = Path('weapon_detection/kaggle_exp/weights/last.pt')
        
        print(f"\nModele zapisane:")
        print(f"  Najlepszy: {best_model}")
        print(f"  Ostatni: {last_model}")
        
        # Wyniki
        print(f"\nWyniki końcowe:")
        try:
            metrics = results.results_dict
            print(f"  mAP50: {metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
            print(f"  mAP50-95: {metrics.get('metrics/mAP50-95(B)', 'N/A'):.3f}")
            print(f"  Precision: {metrics.get('metrics/precision(B)', 'N/A'):.3f}")
            print(f"  Recall: {metrics.get('metrics/recall(B)', 'N/A'):.3f}")
        except:
            print("  (metryki niedostępne)")
        
        # Walidacja
        print("\n" + "="*60)
        print("Walidacja na zbiorze testowym...")
        print("="*60)
        
        best_trained_model = YOLO(str(best_model))
        val_metrics = best_trained_model.val()
        
        print(f"\nWyniki walidacji:")
        print(f"  mAP50: {val_metrics.box.map50:.3f}")
        print(f"  mAP50-95: {val_metrics.box.map:.3f}")
        print(f"  Precision: {val_metrics.box.mp:.3f}")
        print(f"  Recall: {val_metrics.box.mr:.3f}")
        
        # Podsumowanie
        print("\n" + "="*60)
        print("NASTĘPNE KROKI")
        print("="*60)
        print(f"\n1. Obejrzyj wykresy i metryki:")
        print(f"   weapon_detection/kaggle_exp/")
        print(f"\n2. Testuj model na video:")
        print(f"   python detect_video.py --model {best_model} --video test.mp4")
        print(f"\n3. Testuj na webcam:")
        print(f"   python detect_video.py --model {best_model} --video 0")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Trening przerwany (Ctrl+C)")
        print("Model zapisany w ostatnim checkpoincie:")
        print("  weapon_detection/kaggle_exp/weights/last.pt")
        
    except Exception as e:
        print(f"\n✗ Błąd podczas treningu:")
        print(f"  {e}")
        print("\nSprawdź logi powyżej.")
        import traceback
        traceback.print_exc()

    print("\n" + "="*60)
    print("Koniec skryptu")
    print("="*60)

if __name__ == '__main__':
    main()