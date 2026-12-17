# Architektura systemu predykcji xG

## 1. Cel i zakres systemu

System wyznacza wartość expected goals (xG) dla pojedynczego strzału na podstawie:

- jednej klatki obrazu meczu,
- pozycji piłki odtworzonej z obrazu,
- metadanych strzału podanych przez użytkownika.

System składa się z dwóch głównych części:

1. **Ścieżki online** — interfejs Streamlit, API FastAPI oraz pipeline wizyjno-predykcyjny używany do analizy klatki.
2. **Ścieżki offline** — przygotowanie danych StatsBomb, trenowanie i ocena modelu xG oraz eksport artefaktu używanego przez API.

Narzędzia w `training/vision` służą dodatkowo do ręcznego testowania poszczególnych etapów wizji komputerowej. Nie uczestniczą w obsłudze żądań API.

## 2. Widok wysokopoziomowy

```mermaid
flowchart LR
    U["Użytkownik"] --> FE["Frontend Streamlit"]
    FE -->|"multipart/form-data"| API["API FastAPI"]

    subgraph ONLINE["Pipeline analizy online"]
        API --> ORCH["ShotAnalyzer"]
        ORCH --> CAL["Kalibracja PnLCalib"]
        ORCH --> BALL["Detekcja YOLO lub wybór ręczny"]
        CAL --> TR["Piksel → metry → StatsBomb"]
        BALL --> TR
        TR --> GEO["Odległość i kąt strzału"]
        GEO --> XG["Pipeline scikit-learn"]
    end

    XG -->|"JSON z xG i diagnostyką"| FE

    subgraph OFFLINE["Pipeline danych i uczenia"]
        SB["StatsBomb Open Data"] --> ETL["Ekstrakcja i budowa cech"]
        ETL --> TRAIN["Trening i ewaluacja"]
        TRAIN --> EXP["Eksport joblib"]
    end

    EXP --> MODEL["api/models/xg_xgboost.joblib"]
    MODEL --> XG
    W["Wagi PnLCalib i YOLO"] --> CAL
    W --> BALL
```

## 3. Podział odpowiedzialności

| Warstwa | Lokalizacja | Odpowiedzialność |
|---|---|---|
| Interfejs użytkownika | `frontend/app.py` | Wczytanie obrazu i metadanych, wysłanie żądania, weryfikacja detekcji piłki, prezentacja wyniku. |
| HTTP API | `api/app/main.py`, `api/app/routers` | Cykl życia modeli, walidacja pliku i formularza, serializacja odpowiedzi, mapowanie błędów domenowych na HTTP. |
| Orkiestracja analizy | `api/app/services/shot_analyzer.py` | Uruchomienie wszystkich etapów w prawidłowej kolejności i zbudowanie rekordu dla modelu xG. |
| Wizja komputerowa | `camera_calibration.py`, `ball_detection.py` | Odtworzenie geometrii kamery oraz automatyczne znalezienie piłki. |
| Geometria | `coordinate_transform.py`, `geometry.py` | Rzutowanie punktu z obrazu na boisko, zmiana układu współrzędnych, odległość i kąt strzału. |
| Predykcja xG | `xg_predictor.py` | Walidacja 11 cech i obliczenie `P(is_goal = 1)` z wyeksportowanego pipeline'u. |
| Schematy i błędy | `api/app/schemas`, `errors.py`, `exception_handlers.py` | Publiczny kontrakt JSON, stabilne kody błędów i ostrzeżeń. |
| Przygotowanie i uczenie | `training/xg` | ETL danych StatsBomb, eksperymenty MLflow, ewaluacja i eksport modelu produkcyjnego. |
| Diagnostyka wizji | `training/vision` | Uruchamianie całego pipeline'u z CLI i odrębne testy modeli, homografii oraz pozycji piłki. |

## 4. Proces uruchamiania systemu online

### 4.1. Uruchomienie API

Punktem wejścia jest `api/app/main.py`. Przykładowe uruchomienie:

```powershell
uvicorn api.app.main:app --host 127.0.0.1 --port 8000
```

Podczas startu procesu FastAPI:

1. `build_default_analyzer(device="cpu")` tworzy jeden obiekt `ShotAnalyzer`.
2. Tworzone są współdzielone w danym procesie obiekty kalibratora PnLCalib, detektora YOLO i predyktora xG.
3. Predyktor od razu wczytuje `api/models/xg_logistic_regression.joblib` i sprawdza jego interfejs, kolejność cech oraz obecność klasy pozytywnej `1`.
4. Sieci PnLCalib i YOLO pozostają niewczytane do pamięci urządzenia aż do pierwszej analizy, w której są potrzebne.
5. Tworzony jest `asyncio.Lock`, który serializuje analizy: w ramach jednego procesu API tylko jedno żądanie `/analyze` wykonuje kosztowny pipeline w danym momencie.

Przy zamknięciu aplikacji referencje do analizatora i blokady są usuwane ze stanu FastAPI. Cache `lru_cache` i blokada działają per proces. Uruchomienie wielu workerów tworzy osobny komplet modeli i osobną blokadę w każdym workerze, a więc zwiększa zużycie pamięci.

### 4.2. Uruchomienie frontendu

Punktem wejścia jest `frontend/app.py`:

```powershell
streamlit run frontend/app.py
```

Frontend łączy się domyślnie z `http://127.0.0.1:8000`. Adres można zmienić zmienną środowiskową `API_BASE_URL`. Limit oczekiwania na analizę wynosi 120 sekund.

Stan bieżącej analizy jest przechowywany w `st.session_state`, czyli w sesji przeglądarki, a nie w API ani w bazie danych. Zmiana obrazu usuwa stary wynik, obraz, ręczne zaznaczenie i dane żądania.

## 5. Proces obsługi żądania analizy

### 5.1. Sekwencja wywołań

```mermaid
sequenceDiagram
    actor U as Użytkownik
    participant F as Streamlit
    participant A as FastAPI /analyze
    participant S as ShotAnalyzer
    participant C as PnLCalib
    participant B as YOLO
    participant G as Transformacje i geometria
    participant X as Model xG

    U->>F: Obraz + metadane
    F->>A: POST multipart/form-data
    A->>A: Typ, rozmiar i dekodowanie obrazu
    A->>A: Sprawdzenie kompletności ręcznego bbox
    A->>S: analyze(frame, metadata, manual_bbox?)
    S->>S: Walidacja metadanych
    S->>C: Kalibracja klatki
    C-->>S: Homografia image_to_world
    alt Brak ręcznego zaznaczenia
        S->>B: Detekcja piłki
        B-->>S: Główny bbox + ostrzeżenia
    else Ręczne zaznaczenie
        S->>S: Walidacja bbox i wyznaczenie środka
    end
    S->>G: Piksel → boisko → StatsBomb
    G-->>S: Pozycja, odległość, kąt
    S->>X: 11 cech strzału
    X-->>S: P(is_goal=1)
    S-->>A: Wynik domenowy
    A-->>F: JSON
    F-->>U: Weryfikacja detekcji i wynik xG
```

### 5.2. Proces wejściowy w interfejsie

Użytkownik:

1. Wybiera obraz JPG, JPEG lub PNG o rozmiarze do 10 MB.
2. Podaje stronę atakowanej bramki, minutę, sekundę, część ciała, typ i technikę strzału, wzorzec gry oraz informację o presji.
3. Uruchamia analizę.
4. Frontend wysyła plik i pola formularza do `POST /analyze` jako `multipart/form-data`.

Frontend może osobno wywołać `GET /health`, aby sprawdzić dostępność API.

### 5.3. Walidacja HTTP i dekodowanie obrazu

Router `api/app/routers/analyze.py` wykonuje walidację niezależną od logiki modelu:

- akceptuje tylko `image/png` i `image/jpeg`;
- odrzuca plik większy niż 10 MB kodem HTTP 413;
- odrzuca pusty lub niedekodowalny obraz kodem HTTP 400;
- dekoduje bajty przez OpenCV do tablicy BGR `numpy.ndarray`;
- wymaga wszystkich czterech współrzędnych ręcznego prostokąta albo żadnej z nich.

FastAPI i Pydantic odpowiadają także za typowanie pól formularza oraz walidację struktury odpowiedzi.

Po wstępnej walidacji router przejmuje blokadę analizy i uruchamia synchroniczny `ShotAnalyzer.analyze()` w puli wątków. Dzięki temu pętla zdarzeń FastAPI nie wykonuje bezpośrednio obliczeń CPU, ale blokada nadal ogranicza pipeline do jednego równoległego wykonania w procesie.

### 5.4. Walidacja metadanych

`ShotMetadata.from_mapping()` normalizuje i sprawdza dane:

- `goal_side`: `left` albo `right`;
- `minute`: liczba całkowita 0–180;
- `second`: liczba całkowita 0–59;
- `under_pressure`: wartość logiczna lub rozpoznawany odpowiednik `0/1`, `yes/no`, `true/false`;
- pola kategoryczne: muszą należeć do kategorii znanych z danych uczących.

Błędne dane kończą proces kodem domenowym `INVALID_METADATA` i odpowiedzią HTTP 422.

### 5.5. Kalibracja kamery PnLCalib

Kalibracja jest wykonywana dla każdego żądania, również gdy użytkownik podał ręczną pozycję piłki.

Proces w `PnLCalibrator.calibrate()`:

1. Przy pierwszym użyciu wczytuje konfiguracje HRNet oraz wagi `api/models/pnlcalib/SV_kp` i `SV_lines`.
2. Skaluje klatkę do 960×540, zmienia BGR na RGB i buduje tensor PyTorch.
3. Pierwsza sieć generuje mapy cieplne punktów charakterystycznych boiska, a druga mapy linii.
4. Wyniki są filtrowane progami odpowiednio `0.3434` i `0.7867` oraz uzupełniane przez funkcje PnLCalib.
5. `FramebyFrameCalib.heuristic_voting()` estymuje parametry wewnętrzne i zewnętrzne kamery.
6. Z parametrów powstaje macierz projekcji 3×4.
7. Dla płaszczyzny murawy `z=0` wyznaczane są homografie `world_to_image` i odwrotna `image_to_world`.

Brak wymaganych wag, brak wystarczających punktów boiska, osobliwa homografia albo błąd modelu kończą analizę kodem `CALIBRATION_FAILED`.

### 5.6. Automatyczna detekcja piłki

Jeżeli nie przekazano ręcznego prostokąta, `BallDetector`:

1. Przy pierwszym użyciu wczytuje `api/models/yolo-football-ball-detection.pt` przez Ultralytics.
2. Uruchamia YOLO z rozmiarem wejścia 1280 i minimalnym confidence `0.15`.
3. Zamienia każdy wynik na prostokąt `(x1, y1, x2, y2)`, jego środek i dolny środek.
4. Sortuje kandydatów malejąco po confidence i wybiera pierwszego.
5. Zwraca ostrzeżenia, gdy wykryto wiele piłek, kilku kandydatów ma podobną pewność lub pewność wybranego wyniku jest mniejsza niż `0.25`.

Brak detekcji kończy request błędem `BALL_NOT_DETECTED` (frontend proponuje wtedy ręczne wskazanie piłki, patrz 5.7). Ostrzeżenia nie zatrzymują predykcji.

Do dalszych obliczeń używany jest **środek bounding boxa**. Dolny środek jest obliczany i zwracany diagnostycznie, ale nie wpływa na pozycję ani xG.

### 5.7. Ręczna pozycja piłki

Gdy żądanie zawiera cztery współrzędne:

1. YOLO jest całkowicie pomijane.
2. Prostokąt jest normalizowany tak, aby lewa współrzędna była mniejsza od prawej, a górna od dolnej.
3. System sprawdza skończoność liczb, niezerowy rozmiar oraz położenie całego prostokąta wewnątrz obrazu.
4. Środek prostokąta staje się punktem rzutowanym na boisko.
5. W wyniku `source` ma wartość `manual`, `confidence` jest `null`, a `detections_count` wynosi 0.

Nieprawidłowy prostokąt zwraca `INVALID_BALL_SELECTION` i HTTP 422.

W interfejsie ręczna korekta jest procesem dwuetapowym. Najpierw wykonywana jest pełna analiza automatyczna. Użytkownik może ją zaakceptować albo narysować czerwony prostokąt. Po zaakceptowaniu korekty frontend wysyła drugi pełny request z tym samym obrazem i metadanymi oraz ręcznym bbox. Drugi request ponownie kalibruje kamerę i przelicza xG, ale pomija YOLO.

Jeśli pierwszy request kończy się błędem `BALL_NOT_DETECTED`, frontend nie przerywa analizy: pokazuje obraz bez zielonego prostokąta, ostrzeżenie o braku detekcji i to samo narzędzie zaznaczania. Przycisk akceptacji detekcji automatycznej jest wtedy nieaktywny, a po narysowaniu prostokąta wysyłany jest request z ręcznym bbox. Pozostałe błędy API są wyświetlane jako komunikat i kończą analizę.

### 5.8. Transformacja współrzędnych

Punkt obrazu `(pixel_x, pixel_y)` jest mnożony przez homografię `image_to_world`. Po podzieleniu przez współrzędną jednorodną powstaje punkt murawy w metrach, w układzie PnLCalib:

- długość boiska: od `-52.5` do `52.5` m,
- szerokość boiska: od `-34` do `34` m.

Następnie punkt jest przeliczany do układu StatsBomb 120×80. Jednostka StatsBomb odpowiada jardowi (punkt karny leży 12 jednostek od bramki, pole karne ma głębokość 18 jednostek), dlatego przesunięcie względem środka atakowanej linii bramkowej jest dzielone przez `0.9144` m na jednostkę. Liniowe rozciągnięcie boiska 105×68 m na 120×80 umieszczałoby rzut karny z 11 m w punkcie `x≈107.4` zamiast `x=108`, z którego w danych treningowych wykonano wszystkie karne. Model zawsze oczekuje atakowanej bramki przy `x=120`:

- dla `goal_side=right` osie zachowują kierunek;
- dla `goal_side=left` obie osie są obracane o 180°.

Współrzędne nie są przycinane do granic boiska. Wynik spoza zakresu 0–120 i 0–80 powoduje ostrzeżenie `POSITION_OUTSIDE_PITCH`, ale nadal trafia do obliczeń geometrii i modelu.

### 5.9. Geometria strzału

W układzie StatsBomb przyjęto:

- środek bramki `(120, 40)`;
- słupki `(120, 36)` oraz `(120, 44)`.

`calculate_distance_to_goal()` oblicza odległość euklidesową do środka bramki w jednostkach StatsBomb. `calculate_shot_angle()` oblicza widoczny kąt między wektorami do słupków w radianach, stabilnym wzorem `atan2(abs(cross), dot)`.

Frontend prezentuje kąt po przeliczeniu na stopnie. Wyświetlaną odległość w metrach oblicza z pola `geometry.distance_to_goal`, mnożąc je przez `0.9144` (1 jednostka StatsBomb = 1 jard). Pole `geometry.distance_to_goal` w odpowiedzi API pozostaje natomiast w jednostkach StatsBomb.

### 5.10. Predykcja xG

`XGPredictor` buduje dokładnie jeden rekord o 11 cechach, w kolejności wymaganej przez model:

1. `minute`,
2. `second`,
3. `x`,
4. `y`,
5. `distance_to_goal`,
6. `angle_to_goal`,
7. `under_pressure`,
8. `shot_body_part`,
9. `shot_type`,
10. `shot_technique`,
11. `play_pattern`.

Artefakt joblib jest pełnym pipeline'em scikit-learn:

- `StandardScaler` skaluje sześć cech numerycznych;
- cecha binarna przechodzi bez zmian;
- `OneHotEncoder(handle_unknown="ignore")` koduje cztery cechy kategoryczne;
- regresja logistyczna L2 (`C=0.1`, solver `lbfgs`) oblicza prawdopodobieństwa.

Wynikiem xG jest `predict_proba()` dla klasy `is_goal=1`, a więc liczba z przedziału `[0, 1]`. Brak cech, nieprawidłowe typy, niezgodny artefakt lub błąd predykcji zwraca `PREDICTION_FAILED` i HTTP 500.

## 6. Publiczne endpointy API

| Metoda i ścieżka | Działanie |
|---|---|
| `GET /` | Prosta odpowiedź informacyjna `{"message": "Hello World"}`. |
| `GET /health` | Zwraca `{"status": "ok"}`; nie uruchamia testowej inferencji modeli. |
| `GET /model-info` | Zwraca nazwę i plik modelu xG, klasy, klasę pozytywną oraz kolejność 11 cech. |
| `POST /analyze` | Przyjmuje obraz, metadane i opcjonalny ręczny bbox; zwraca pełny wynik analizy. |

Odpowiedź sukcesu zawiera:

- `ball_detection` — źródło, confidence, bbox, użyty punkt i liczba detekcji;
- `position` — współrzędne w metrach PnLCalib i w układzie StatsBomb;
- `geometry` — odległość i kąt;
- `prediction` — xG oraz nazwa modelu;
- `warnings` — nieterminalne problemy diagnostyczne.

## 7. Obsługa błędów i ostrzeżeń

`AnalysisError` oddziela spodziewane błędy domenowe od błędów technicznych. Handler FastAPI zwraca jednolitą strukturę:

```json
{
  "status": "error",
  "error": {
    "code": "CALIBRATION_FAILED",
    "message": "...",
    "details": {}
  },
  "warnings": []
}
```

Mapowanie kodów:

| Kod | Typ | HTTP | Znaczenie |
|---|---|---:|---|
| `INVALID_METADATA` | błąd | 422 | Metadane są brakujące lub spoza kontraktu modelu. |
| `BALL_NOT_DETECTED` | błąd | 422 | YOLO nie znalazło użytecznej piłki lub nie mogło się uruchomić. |
| `CALIBRATION_FAILED` | błąd | 422 | Nie udało się odtworzyć kamery lub rzutować punktu. |
| `INVALID_BALL_SELECTION` | błąd | 422 | Ręczny bbox jest niekompletny lub nieprawidłowy. |
| `PREDICTION_FAILED` | błąd | 500 | Artefakt albo wywołanie modelu xG jest nieprawidłowe. |
| `MULTIPLE_BALLS_DETECTED` | ostrzeżenie | — | Znaleziono więcej niż jeden bbox. |
| `MULTIPLE_BALL_CANDIDATES` | ostrzeżenie | — | Najlepsi kandydaci mają zbliżone confidence. |
| `LOW_BALL_CONFIDENCE` | ostrzeżenie | — | Confidence wybranego bbox jest poniżej progu ostrzegawczego. |
| `POSITION_OUTSIDE_PITCH` | ostrzeżenie | — | Rzutowany punkt leży poza boiskiem; nie jest przycinany. |

Walidacja samego protokołu HTTP może ponadto zwrócić standardowe odpowiedzi FastAPI 400, 413, 415 lub 422, które nie mają struktury `AnalysisError`.

## 8. Pipeline przygotowania danych i uczenia modelu xG

Proces jest offline i uruchamia się skryptami z katalogu głównego repozytorium. Skrypty mają zależności plikowe, dlatego należy wykonywać je w kolejności numerów.

```mermaid
flowchart LR
    C["competitions.json"] --> P01["01: przegląd rozgrywek"]
    M["matches/*.json"] --> P02["02: listy meczów"]
    P02 --> MC["matches_*.csv"]
    E["events/*.json"] --> P03["03: ekstrakcja strzałów"]
    MC --> P03
    P03 --> RAW["shots_raw.csv"]
    RAW --> P04["04: budowa cech"]
    P04 --> INPUT["shots_model_input.csv"]
    INPUT --> P05["05: baseline"]
    INPUT --> P06["06: CV"]
    INPUT --> P07["07: model finalny"]
    P07 --> SPLIT["final_split_indices.csv"]
    INPUT --> EXP["export_xg_pipeline.py"]
    SPLIT --> EXP
    EXP --> JOBLIB["xg_logistic_regression.joblib"]
```

### 8.1. Proces 01 — rozpoznanie dostępnych danych

`training/xg/01_check_data.py` wczytuje `competitions.json`, filtruje nazwy zawierające World Cup, Champions League lub La Liga i wypisuje identyfikatory rozgrywek oraz sezonów. Nie zapisuje artefaktu i służy do ręcznego rozpoznania danych wejściowych.

### 8.2. Proces 02 — budowa list meczów

`training/xg/02_load_matches.py` wczytuje jawnie wskazane pliki StatsBomb dla MŚ 2018 i 2022 oraz Ligi Mistrzów 2013–2018. Każdy sezon zapisuje jako osobny `data/processed/matches_*.csv`. Pliki te są indeksami meczów potrzebnymi kolejnemu etapowi.

### 8.3. Proces 03 — ekstrakcja zdarzeń strzałów

`training/xg/03_extract_shots.py`:

1. Łączy przygotowane listy meczów.
2. Dla każdego `match_id` wczytuje `data/raw/statsbomb/open-data/data/events/<match_id>.json`.
3. Rozwija nazwę typu zdarzenia i zachowuje tylko rekordy `Shot`.
4. Dodaje `match_id`, łączy wszystkie strzały i zapisuje `data/processed/shots_raw.csv`.

Stan bieżącej implementacji zawiera listę Ligi Mistrzów 2015 dwa razy. Oznacza to, że jej mecze i strzały są duplikowane w wynikowym zbiorze, dopóki lista w `03_extract_shots.py` nie zostanie poprawiona.

### 8.4. Proces 04 — parsowanie i budowa cech

`training/xg/04_build_features.py` zamienia zagnieżdżone struktury StatsBomb zapisane w CSV na płaską tabelę:

- wydobywa czas i lokalizację strzału;
- wydobywa wzorzec gry, wynik, część ciała, typ i technikę;
- zachowuje referencyjne `statsbomb_xg` do analiz, ale nie używa go jako cechy modelu;
- buduje target `is_goal`;
- koduje obecność `under_pressure` jako 0/1;
- liczy odległość do środka bramki i kąt między słupkami;
- usuwa rekordy bez krytycznych pól.

Powstają trzy zbiory:

| Plik | Zawartość |
|---|---|
| `shots_features.csv` | Pełny przetworzony zbiór wraz z polami diagnostycznymi. |
| `shots_features_without_penalties.csv` | Wariant bez rzutów karnych. |
| `shots_model_input.csv` | 11 cech używanych przez model i target `is_goal`. |

Model produkcyjny korzysta z `shots_model_input.csv`, który zawiera również rzuty karne.

### 8.5. Proces 05 — model bazowy

`training/xg/05_train_baseline_model.py`:

1. Dzieli dane stratifikowanie na 75% treningu i 25% testu (`random_state=29`).
2. Skaluje cechy numeryczne, przepuszcza binarną i koduje kategorie one-hot.
3. Trenuje regresję logistyczną Elastic Net.
4. Wyznacza ROC AUC, LogLoss, Brier score i macierz pomyłek przy progu 0.5.
5. Generuje wykres ROC, kalibracji i histogram prawdopodobieństw.
6. Zapisuje parametry, metryki, wykresy i model do MLflow oraz `data/processed/logistic_regression_baseline`.

Skrypt wykonuje pracę bezpośrednio przy imporcie; nie ma funkcji `main()`.

### 8.6. Proces 06 — walidacja krzyżowa konfiguracji

`training/xg/06_logistic_regression_cv.py` zachowuje odłożony test 25%, a wyłącznie na pozostałych 75% wykonuje pięciokrotny `StratifiedKFold`. Dla każdego folda klonuje cały pipeline, aby preprocessing był dopasowany tylko do danych danego treningu.

Proces zapisuje wyniki każdego folda, średnie i odchylenia LogLoss/Brier/ROC AUC, liczbę aktywnych współczynników, końcową ocenę na teście, współczynniki cech, wykresy i artefakt MLflow. Konfiguracja w pliku jest jedną konkretną próbą; porównanie wielu konfiguracji wymaga zmiany stałych i kolejnych uruchomień.

Tak jak proces 05, skrypt wykonuje eksperyment przy imporcie.

### 8.7. Proces 07 — uczenie i ocena modelu finalnego

`training/xg/07_train_final_logistic_regression.py` wykorzystuje wybraną konfigurację L2, `C=0.1`, `lbfgs`:

1. Tworzy stratifikowany podział 75/25 z `random_state=101`.
2. Zapisuje indeksy obu części do `final_split_indices.csv`, aby inne modele można było ocenić dokładnie na tych samych rekordach.
3. Dopasowuje pełny pipeline na treningu.
4. Ocenia model tylko raz na końcowym teście.
5. Porównuje LogLoss i Brier score z naiwnym prawdopodobieństwem równym częstości goli w treningu.
6. Zapisuje metryki, predykcje testowe, macierz pomyłek, współczynniki i wykresy.
7. Rejestruje pipeline oraz artefakty w eksperymencie MLflow `xg_final_models`.

Ten skrypt również wykonuje pracę przy imporcie.

### 8.8. Proces 08 — Random Forest

`training/xg/08_random_forest_cv.py` jest obecnie szkieletem zawierającym tylko importy. Nie wczytuje danych, nie trenuje Random Forest i nie tworzy artefaktów. Nie jest więc aktywnym procesem systemu.

### 8.9. Eksport modelu produkcyjnego

`training/xg/export_xg_pipeline.py` tworzy artefakt wykorzystywany przez API:

```powershell
python training/xg/export_xg_pipeline.py
```

Skrypt:

1. Wczytuje `shots_model_input.csv`.
2. Odtwarza dokładnie część treningową z `final_split_indices.csv`.
3. Buduje tę samą konfigurację preprocessingu i regresji logistycznej co proces finalny.
4. Dopasowuje pipeline tylko na indeksach treningowych.
5. Zapisuje go przez joblib do `api/models/xg_logistic_regression.joblib`.
6. Ponownie wczytuje artefakt i sprawdza kolejność cech, klasy oraz prawdopodobieństwo na jednym rekordzie testowym.

API nie czyta bazy MLflow przy predykcji. Jedynym artefaktem modelu xG potrzebnym w ścieżce online jest plik joblib.

## 9. Procesy diagnostyczne wizji komputerowej

### 9.1. Pełna analiza z linii poleceń

`training/vision/analyze_shot.py` buduje ten sam `ShotAnalyzer`, którego używa API. Przyjmuje ścieżkę obrazu i metadane, wypisuje wynik jako JSON oraz zwraca kod procesu:

- `0` — sukces,
- `2` — kontrolowany `AnalysisError`,
- `3` — nieoczekiwany błąd opakowany jako `PREDICTION_FAILED`.

Jest to najprostszy sposób testowania pipeline'u bez Streamlit i HTTP.

### 9.2. Test detekcji piłki

`training/vision/test_ball_detection.py` pobiera w razie potrzeby model YOLO z Hugging Face, uruchamia detekcję dla obrazu, wypisuje współrzędne i confidence wszystkich wyników oraz zapisuje obraz z naniesionymi bboxami do `outputs/vision`.

### 9.3. Test detekcji punktów boiska

`training/vision/test_pitch_detection.py` używa odrębnego modelu Soccana do wykrywania punktów charakterystycznych. Wybiera najlepszą detekcję, filtruje punkty po confidence, zapisuje obraz oraz CSV ze współrzędnymi do `outputs/vision`.

Ten model i skrypt nie są używane przez produkcyjny `PnLCalibrator`, który korzysta z dwóch modeli HRNet z PnLCalib.

### 9.4. Test pozycji piłki

`training/vision/test_ball_position.py` łączy detekcję YOLO z wcześniej zapisaną homografią. Porównuje rzutowanie środka i dolnego środka bbox, wylicza pozycje oraz geometrię, zapisuje obraz diagnostyczny i otwiera okno OpenCV do ręcznego kliknięcia pozycji piłki.

Jest to narzędzie walidacyjne, a nie implementacja wywoływana przez API.

### 9.5. Interaktywny test piksel → boisko

`training/vision/test_pixel_to_pitch.py` wczytuje obraz oraz zapisane macierze homografii. Po kliknięciu punktu w oknie OpenCV wypisuje współrzędne w metrach i StatsBomb oraz może rzutować pozycje słupków z powrotem na obraz. Służy do ręcznej kontroli kierunku osi i poprawności kalibracji.

## 10. Dane i artefakty

| Lokalizacja | Rola |
|---|---|
| `data/raw/statsbomb/open-data` | Niezmienione dane źródłowe StatsBomb. |
| `data/processed` | Tabele pośrednie, dane modelowe, metryki i wykresy eksperymentów. |
| `api/models/xg_logistic_regression.joblib` | Produkcyjny pipeline xG. |
| `api/models/yolo-football-ball-detection.pt` | Produkcyjny detektor piłki. |
| `api/models/pnlcalib/SV_kp`, `SV_lines` | Produkcyjne modele kalibracji kamery. |
| `api/models/Model/weights/best.pt` | Model używany przez diagnostykę punktów boiska, nie przez API. |
| `mlflow.db`, `mlruns` | Lokalny tracking eksperymentów i artefaktów MLflow. |
| `outputs/vision` | Obrazy, CSV i macierze tworzone przez narzędzia diagnostyczne. |
| `outputs/matplotlib_config`, `outputs/ultralytics_config` | Zapisywalne katalogi konfiguracyjne bibliotek uruchamianych przez API. |

## 11. Stan, współbieżność i trwałość

- API nie używa bazy danych w ścieżce predykcji i nie zapisuje historii analiz.
- Obraz istnieje w pamięci tylko podczas żądania; wynik wraca do klienta jako JSON.
- Frontend przechowuje aktualny obraz, wynik i ręczną korektę w sesji Streamlit.
- Modele są współdzielone przez żądania w obrębie jednego procesu API.
- Blokada zapobiega równoczesnemu użyciu modeli w obrębie procesu.
- Artefakty offline są trwałe na dysku, natomiast eksperymenty ML są rejestrowane w lokalnym MLflow.

## 12. Testy automatyczne

```powershell
python -m unittest discover -s api/tests -v
```

Zakres testów:

- `test_services.py` — transformacje, geometria, wybór detekcji, metadane, ręczny bbox i orkiestracja z atrapami modeli;
- `test_api.py` — endpointy, limity pliku, formaty obrazów, mapowanie błędów i pełne żądania analizy;
- `test_xg_predictor_integration.py` — zgodność prawdziwego artefaktu joblib z kontraktem aplikacji.

## 13. Najważniejsze ograniczenia obecnej architektury

1. Pipeline działa na jednej klatce, bez informacji czasowej z wideo i bez śledzenia piłki.
2. Użytkownik ręcznie dostarcza metadane, których nie wyznacza obraz.
3. Kalibracja musi udać się dla każdej analizy; ręczne wskazanie piłki nie jest obejściem braku widocznych linii boiska.
4. Do rzutowania używany jest środek bbox piłki, nie jej punkt styku z murawą.
5. Współrzędne poza boiskiem generują tylko ostrzeżenie i nadal mogą wpłynąć na xG.
6. `GET /health` potwierdza działanie procesu HTTP, lecz nie weryfikuje inferencji PnLCalib ani YOLO.
7. Jedna blokada upraszcza bezpieczeństwo modeli, ale ogranicza przepustowość pojedynczego procesu API.
8. Skrypty 05–07 uruchamiają eksperyment już przy imporcie, co utrudnia ich bezpieczne wykorzystanie jako biblioteki.
9. Proces 03 duplikuje sezon Ligi Mistrzów 2015 w zbiorze uczącym.
10. Proces Random Forest jest tylko szkieletem i nie uczestniczy w porównaniu modeli.
