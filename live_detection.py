#live_detection.py
"""
Live weapon detection z webcam
Uruchom: python live_detection.py
"""

import cv2
import torch
from ultralytics import YOLO
from pathlib import Path
import time

def main():
    print("="*60)
    print("LIVE WEAPON DETECTION - WEBCAM")
    print("="*60)
    
    # Sprawdź GPU
    if torch.cuda.is_available():
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("⚠️  CPU mode (może być wolniejsze)")
        device = 'cpu'
    
    # Znajdź model
    model_path = Path('weapon_detection/kaggle_exp/weights/best.pt')
    
    if not model_path.exists():
        print(f"\n✗ Model nie znaleziony: {model_path}")
        print("\nSprawdź dostępne modele:")
        
        # Szukaj modeli
        weapon_dir = Path('weapon_detection')
        if weapon_dir.exists():
            for model_file in weapon_dir.rglob('best.pt'):
                print(f"  - {model_file}")
        
        alt_path = input("\nPodaj ścieżkę do modelu (lub Enter aby wyjść): ").strip()
        if alt_path:
            model_path = Path(alt_path)
        else:
            return
    
    print(f"✓ Ładowanie modelu: {model_path}")
    model = YOLO(str(model_path))
    print("✓ Model załadowany")
    
    # Pokaż klasy
    print(f"\nWykrywane klasy:")
    for cls_id, cls_name in model.names.items():
        print(f"  {cls_id}: {cls_name}")
    
    # Konfiguracja
    conf_threshold = 0.5
    print(f"\nUstawienia:")
    print(f"  Confidence threshold: {conf_threshold}")
    print(f"  Device: {'GPU' if device == 0 else 'CPU'}")
    
    # Otwórz webcam
    print(f"\n✓ Otwieranie webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("✗ Nie można otworzyć webcam!")
        print("\nSprawdź czy:")
        print("  - Kamera jest podłączona")
        print("  - Żadna inna aplikacja nie używa kamery")
        print("  - Sterowniki kamery są zainstalowane")
        return
    
    # Ustawienia kamery (opcjonalne)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"✓ Webcam aktywna: {width}x{height}")
    
    # Kolory dla alertu
    COLOR_SAFE = (0, 255, 0)      # Zielony
    COLOR_DANGER = (0, 0, 255)    # Czerwony
    COLOR_WARNING = (0, 165, 255) # Pomarańczowy
    
    print("\n" + "="*60)
    print("ROZPOCZĘTO DETEKCJĘ")
    print("="*60)
    print("Pokaż nóż, pistolet lub karabin przed kamerą")
    print("Naciśnij 'q' aby zakończyć")
    print("Naciśnij 's' aby zrobić screenshot")
    print("="*60 + "\n")
    
    # Statystyki
    frame_count = 0
    fps_start_time = time.time()
    fps = 0
    alert_count = 0
    last_alert_time = 0
    alert_cooldown = 2  # sekundy między alertami
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("✗ Błąd odczytu klatki z kamery")
                break
            
            frame_count += 1
            
            # Oblicz FPS co 30 klatek
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start_time)
                fps_start_time = time.time()
            
            # Detekcja (co klatkę dla płynności)
            results = model(frame, conf=conf_threshold, device=device, verbose=False)[0]
            
            # Sprawdź czy wykryto niebezpieczne obiekty
            danger_detected = False
            weapon_names = []
            
            for box in results.boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf = float(box.conf[0])
                
                # Wszystkie klasy to broń (pistol, rifle, knife)
                weapon_names.append(f"{cls_name} ({conf:.2f})")
                danger_detected = True
                
                # Rysuj bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                
                # Czerwony box dla broni
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_DANGER, 3)
                
                # Label z nazwą i confidence
                label = f"{cls_name} {conf:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), COLOR_DANGER, -1)
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Wielki alert jeśli wykryto broń
            if danger_detected:
                alert_count += 1
                
                # Migający czerwony prostokąt na całym ekranie
                if frame_count % 10 < 5:  # Miga co 5 klatek
                    cv2.rectangle(frame, (0, 0), (width, height), COLOR_DANGER, 20)
                
                # Wielki napis
                alert_text = "!!! WEAPON DETECTED !!!"
                cv2.putText(frame, alert_text, (50, 80),
                           cv2.FONT_HERSHEY_SIMPLEX, 2.0, COLOR_DANGER, 5)
                
                # Lista wykrytych broni
                y_offset = 150
                for weapon in weapon_names:
                    cv2.putText(frame, f"* {weapon}", (50, y_offset),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_WARNING, 3)
                    y_offset += 40
                
                # Alert w konsoli (z cooldown)
                current_time = time.time()
                if current_time - last_alert_time > alert_cooldown:
                    print(f"⚠️  ALERT! Wykryto: {', '.join(weapon_names)}")
                    last_alert_time = current_time
            
            # Statystyki na ekranie
            stats_bg_height = 120
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (300, stats_bg_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            
            # Tekst statystyk
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Frame: {frame_count}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Alerts: {alert_count}", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       COLOR_DANGER if danger_detected else COLOR_SAFE, 2)
            
            # Status
            status = "DANGER" if danger_detected else "SAFE"
            status_color = COLOR_DANGER if danger_detected else COLOR_SAFE
            cv2.putText(frame, status, (width - 150, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
            
            # Pokaż okno
            cv2.imshow('Weapon Detection - Live', frame)
            
            # Obsługa klawiatury
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n✓ Zakończono przez użytkownika")
                break
            elif key == ord('s'):
                # Screenshot
                screenshot_name = f"alert_screenshot_{int(time.time())}.jpg"
                cv2.imwrite(screenshot_name, frame)
                print(f"✓ Screenshot zapisany: {screenshot_name}")
    
    except KeyboardInterrupt:
        print("\n✓ Przerwano (Ctrl+C)")
    
    finally:
        # Zwolnij zasoby
        cap.release()
        cv2.destroyAllWindows()
        
        # Statystyki końcowe
        print("\n" + "="*60)
        print("STATYSTYKI")
        print("="*60)
        print(f"Przetworzonych klatek: {frame_count}")
        print(f"Wykrytych zagrożeń: {alert_count}")
        print(f"Średnie FPS: {fps:.1f}")
        print("="*60)

if __name__ == '__main__':
    main()