# Hotel Booking Cancellation Prediction

A PyTorch neural network estimates whether a hotel guest will cancel a reservation. The Streamlit app lets you enter one booking at a time, see its cancellation score, and explore how the prediction changes when you edit the reservation.

On **40,509 bookings** with arrivals in 2017, the model achieved **80.4% accuracy** and caught **79.3% of cancellations**. The trained model is included, so you can try the app without downloading the dataset or training the network.

## Run the app

Extract the project ZIP and open a terminal in the folder containing `app.py`. The commands below use a virtual environment to keep the project dependencies separate. Python 3.12 is recommended.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually [http://localhost:8501](http://localhost:8501). Press **Ctrl+C** in the terminal to stop the app.

## Try a prediction

1. Leave the example booking in place and select **Predict cancellation**.
2. Change **Days booked in advance** from 45 to 180 and submit again.
3. Compare the scores. Try changing the number of special requests while keeping everything else fixed.

The app displays a **cancellation warning** when the score reaches **30%**. For example, a score of 35% triggers a warning even though it is below 50%. The notebook selected this cutoff because it gave the highest validation accuracy among the values tested.

The score is a model estimate. A score of 35% does not guarantee that 35 out of 100 similar guests will cancel. Changing an input shows how the model responds, without establishing what causes a cancellation.

## Project files

| File | Purpose |
|---|---|
| [app.py](app.py) | Streamlit form, input checks and prediction display |
| [predict.py](predict.py) | Rebuilds the network, prepares booking details and calculates the score |
| [hotel_final.pt](hotel_final.pt) | Final weights, feature order, category mappings, scaling values and decision cutoff |
| [Hotel_Cancellation_Export.ipynb](Hotel_Cancellation_Export.ipynb) | Data cleaning, exploration, training, evaluation and export |
| [requirements.txt](requirements.txt) | Dependencies for running the app |

Keep the model and both Python files in the same directory. The notebook contains its own training workflow and runs separately on Kaggle.

## Data and preprocessing

The [Hotel Booking Demand dataset on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) contains 119,390 reservations from a city hotel and a resort hotel in Portugal. The target, `is_canceled`, is 1 for canceled bookings and 0 for kept bookings.

The notebook removes 830 rows with missing guest counts, no guests, no overnight stay or a negative daily rate. It retains identical rows because the dataset has no unique booking ID and several rooms in a group can share the same details.

The model uses booking details such as lead time, room type, deposit type, guest history and special requests. Preprocessing calculates total guests and nights, groups uncommon country and agent codes, converts categories into indicator columns, and standardizes the resulting **112 inputs**. The training partition determines the category groups, column order and scaling values.

## Training and evaluation

Bookings are split by scheduled arrival date.

| Partition | Arrival period | Bookings |
|---|---|---:|
| Training | Before October 2016 | 63,691 |
| Validation | October–December 2016 | 14,360 |
| Test | January–August 2017 | 40,509 |
| **Total** | | **118,560** |

The network starts with randomly initialized weights. Two hidden layers use ReLU activations, and a sigmoid converts the final output into a cancellation score.

| Setting | Value |
|---|---|
| Layer sizes | 112 → 64 → 32 → 1 |
| Trainable parameters | 9,345 |
| Optimizer | Adam, learning rate 0.001 |
| Loss | Binary cross-entropy with logits |
| Batch size | 256 |
| Random seed | 42 |

The first run lasted 10 epochs. Validation loss was lowest at epoch 2. After selecting the cutoff, the notebook initialized a fresh network and trained it for two epochs on the combined training and validation rows.

### Results on 2017 arrivals

| Metric | Result | Interpretation |
|---|---:|---|
| Baseline accuracy | 61.2% | Always predicting that a booking is kept |
| Model accuracy | **80.4%** | Share of all bookings classified correctly |
| Cancellation precision | 72.7% | Share of warnings followed by a cancellation |
| Cancellation recall | 79.3% | Share of actual cancellations that triggered a warning |
| Cancellation F1 | 75.9% | Harmonic mean of precision and recall |

The model improved accuracy by **19.2 percentage points** over the baseline. Roughly 27 out of every 100 warnings were false alarms, so a warning is better suited to prompting a confirmation reminder than automatically releasing a room.

### Evaluation limits

The model excludes final reservation status, status date, assigned room, booking changes and waiting time. Some retained details, including special requests, may change after booking. Because the split uses arrival dates, some test bookings may have been made before earlier stays ended.

Several experiments used the same test period. Treat the figures as exploratory results for these two hotels. Before using the model elsewhere, evaluate it on fresh bookings using only information available at the time of prediction.

## Retrain and export on Kaggle

1. Import [Hotel_Cancellation_Export.ipynb](Hotel_Cancellation_Export.ipynb) into Kaggle.
2. Select **Add Input** and attach one copy of [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand). The notebook looks for `hotel_bookings.csv` under `/kaggle/input/`.
3. Select **Run All**. The notebook runs on CPU.
4. Check the last cell for `Verified predictions: 40509`. It reloads the export, checks scores within a tolerance of 0.000001 and verifies that all predicted labels match.
5. Download `/kaggle/working/hotel_final.pt`, replace the local model file and restart Streamlit.

Use **hotel_final.pt** for the app. The intermediate file `validation_only.pt` contains weights from the model-selection stage and lacks the preprocessing settings required by the app.

## Source

António, N., de Almeida, A., & Nunes, L. (2019). [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126). *Data in Brief*, 22, 41–49.
