# Sistema Board Vision

Sistema di Computer Vision per il riconoscimento di cubetti colorati su board 3x8 tramite marker ArUco.

## Panoramica

Sistema completo per rilevare e classificare cubetti colorati su board fisica 3x8. Utilizza marker ArUco per localizzazione, omografia per correzione prospettica e classificazione HSV per rilevamento colori.

## Caratteristiche Principali

- **Rilevamento Marker ArUco**: 4 marker angolari per localizzazione board
- **Correzione Prospettica**: Trasformazione bird-eye con omografia
- **Estrazione Griglia**: 24 celle (3×8) automatiche
- **Classificazione Colori**: HSV per 7 colori + celle vuote
- **Debug Visuale**: Output completi per sviluppo
- **Dataset Tools**: Raccolta e labeling semi-automatico
- **REST API**: Endpoints FastAPI per integrazione
- **Configurazione YAML**: Gestione configurazione flessibile

## Colori Supportati

- `empty` - Nessun cubetto
- `red` - Cubetto rosso
- `blue` - Cubetto blu  
- `green` - Cubetto verde
- `yellow` - Cubetto giallo
- `purple` - Cubetto viola
- `dark_gray` - Cubetto grigio scuro (evita problemi nero)

## Installazione Rapida

### Prerequisiti
- Python 3.11+
- OpenCV 4.8+
- Board A4 stampata con marker ArUco

### Setup
```bash
# Installa dipendenze
pip install -r requirements.txt

# Verifica installazione
python main.py --help
```

## Utilizzo

### Linea di Comando

```bash
# Processa immagine singola
python main.py process image.jpg --debug

# Processa batch immagini
python main.py batch images/ --output results.json

# Avvia server API
python main.py api

# Raccogli dataset
python main.py collect /path/to/photos

# Label dataset
python main.py label
```

### API REST

Server su `http://localhost:8000`

**Endpoint principali:**
- `POST /process` - Processa file immagine
- `POST /process-debug` - Processa con debug
- `GET /health` - Health check
- `GET /config` - Configurazione corrente

**Esempio Python:**
```python
import requests

with open('board_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/process',
        files={'file': f}
    )
result = response.json()
print(result['grid'])
```

## Setup Board Fisica

### Layout Board A4
```
+-----------------------------+
| A (ID:0)           B (ID:1)|
|                             |
|       BOARD 3x8              |
|                             |
| C (ID:2)           D (ID:3)|
+-----------------------------+
```

### Requisiti Marker
- Dizionario OpenCV DICT_4X4_50
- ID marker: 0, 1, 2, 3
- Posizionati agli angoli come sopra
- Completamente visibili

### Requisiti Cubetti
- Dimensioni: più piccoli delle celle
- Colori: palette supportata sopra
- Posizionamento: entro limiti celle, senza sovrapposizione
- Illuminazione: indoor, evitare ombre estreme

## Configurazione

File `configs/config.yaml`:

```yaml
# Dimensioni board
board:
  width: 800
  height: 300

# Griglia
grid:
  rows: 3
  cols: 8
  central_crop_ratio: 0.4

# ArUco
aruco:
  dictionary: "DICT_4X4_50"
  marker_ids: [0, 1, 2, 3]

# Debug
debug:
  enabled: false
  output_dir: "debug"
```

## Struttura Progetto

```
board_vision/
├── api/           # Endpoints FastAPI
├── vision/        # Moduli core vision
│   ├── aruco/     # Rilevamento marker
│   ├── homography/ # Trasformazione prospettica
│   ├── grid/      # Estrazione griglia
│   ├── classifier/ # Classificazione colori
│   ├── dataset_tools/ # Utility dataset
│   └── debug/     # Visualizzazione debug
├── configs/       # File configurazione
├── main.py        # Entry point principale
└── requirements.txt # Dipendenze
```

## Pipeline Elaborazione

1. **Input** → Foto smartphone
2. **ArUco** → Localizza 4 marker angolari  
3. **Omografia** → Calcola trasformazione prospettica
4. **Bird-eye** → Corregge prospettiva e rotazione
5. **Griglia** → Estrae 24 celle individuali
6. **Crop Centrale** → Prende 40-50% area centrale
7. **HSV** → Classifica colore con soglie HSV
8. **JSON** → Restituisce matrice 3×8

## Output Debug

Modalità debug genera:
- `debug/detected_markers.jpg` - Marker rilevati
- `debug/warped_board.jpg` - Board corretta
- `debug/grid_overlay.jpg` - Griglia con classificazioni
- `debug/classified_board.jpg` - Board colorata
- `debug/cells/` - Crop celle organizzate per colore

## Dataset Tools

### Raccolta Automatica
```bash
python main.py collect /path/to/photos
```
Rileva marker, applica correzione, valida qualità.

### Labeling Interattivo
```bash
python main.py label
```
Mostra board con griglia, pre-classifica, permette correzione manuale.

## Formato Risposta API

```json
{
  "success": true,
  "grid": [
    ["red", "empty", "blue", "green", "yellow", "empty", "purple", "dark_gray"],
    ["empty", "red", "empty", "blue", "green", "yellow", "empty", "purple"],
    ["dark_gray", "empty", "red", "empty", "blue", "green", "yellow", "empty"]
  ],
  "message": "Board processata con successo",
  "processing_time": 0.245
}
```

## Performance

- **Accuratezza Target**: ≥90%
- **Tempo Processamento**: ~200-500ms per immagine
- **Input Supportati**: JPEG, PNG, BMP
- **Dimensione Max**: 10MB (configurabile)

## Troubleshooting

### Problemi Comuni

**Marker Non Rilevati**
- Assicura visibilità 4 marker
- Controlla illuminazione
- Verifica ID marker

**Omografia Scadente**
- Marker agli angoli della board
- Evita angoli estremi (>60°)
- Board relativamente piana

**Errori Classificazione**
- Illuminazione consistente
- Colori cubetti corrispondenti palette
- Evita ombre sulle celle

### Modalità Debug
```bash
python main.py process image.jpg --debug
```
Controlla directory `debug/` per risultati intermedi.

## Sviluppo

### Aggiungere Colori
1. Aggiorna `color_classifier.color_ranges` in configurazione
2. Aggiungi soglie HSV per nuovo colore
3. Aggiorna lista `supported_colors`
4. Testa con immagini campione

### Testing
```bash
python -m pytest tests/
```

### Stile Codice
```bash
black .
flake8 .
```

## Architettura Codice

Le funzioni lunghe sono state suddivise in componenti modulari:

### Moduli Principal
- `ArucoDetector`: Rilevamento marker ArUco
- `HomographyTransformer`: Trasformazione prospettica  
- `GridExtractor`: Estrazione celle griglia
- `ColorClassifier`: Classificazione HSV colori
- `DebugVisualizer`: Output debug visuale
- `ConfigManager`: Gestione configurazione YAML

### Principi Design
- **Modularità**: Ogni modulo responsabilità singola
- **Configurabilità**: Parametri via YAML
- **Testabilità**: Funzioni piccole e isolate
- **Estensibilità**: Facile aggiungere nuove funzionalità

## Licenza

[Aggiungi informazioni licenza]

## Supporto

Per problemi e domande:
1. Controlla sezione troubleshooting
2. Rivedi output debug
3. Apri issue con:
   - Immagini campione
   - Configurazione usata
   - Messaggi errore
   - Comportamento atteso vs reale


/home/user/venvs/board_vision_venv