# Analiza pojedynczej klatki strzału

Implementacja punktów 1–5 planu znajduje się w `api/app/services`. Przepływ
wykonuje kolejno kalibrację PnLCalib, detekcję piłki YOLO, transformację do
układu StatsBomb, obliczenie geometrii i predykcję xG.

## Eksport modelu

```powershell
python training/xg/export_xg_pipeline.py
```

Skrypt odtwarza zapisany końcowy podział treningowy, eksportuje cały pipeline
do `api/models/xg_logistic_regression.joblib`, wczytuje go ponownie i sprawdza
`predict_proba()` dla klasy `is_goal = 1`.

## Analiza klatki

```powershell
python training/vision/analyze_shot.py `
  --image data/vision/images/shot5.png `
  --goal-side right `
  --minute 53 `
  --second 24 `
  --body-part "Right Foot" `
  --shot-type "Open Play" `
  --technique "Normal" `
  --play-pattern "Regular Play" `
  --device cpu
```

Flaga `--under-pressure` ustawia presję na `true`; bez niej wartość wynosi
`false`. Wynik lub błąd jest wypisywany jako JSON. Współrzędne pozycji poza
boiskiem nie są przycinane i generują ostrzeżenie `POSITION_OUTSIDE_PITCH`.

## Testy

```powershell
python -m unittest discover -s api/tests -v
```
