from pathlib import Path
import pandas as pd
import torch
from torch import nn

def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    model = nn.Sequential(
        nn.Linear(len(saved['columns']), 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1)
    )
    model.load_state_dict(saved['weights'])
    model.eval()
    return model, saved

def predict(bookings, model, saved):
    rows = bookings.copy()
    rows['country'] = rows['country'].fillna('Unknown')
    rows['agent'] = rows['agent'].fillna(0).astype(int).astype(str)

    for col in ['country', 'agent']:
        rows.loc[~rows[col].isin(saved['categories'][col]), col] = 'Other'

    rows['guests'] = rows['adults'] + rows['children'] + rows['babies']
    rows['nights'] = rows['stays_in_week_nights'] + rows['stays_in_weekend_nights']
    rows['had_cancel'] = (rows['previous_cancellations'] > 0).astype(int)
    rows['had_stay'] = (rows['previous_bookings_not_canceled'] > 0).astype(int)
    rows['short_notice'] = (rows['lead_time'] <= 7).astype(int)
    rows['has_requests'] = (rows['total_of_special_requests'] > 0).astype(int)

    inputs = pd.get_dummies(rows[saved['features']], dtype=float)
    inputs = inputs.reindex(columns=saved['columns'], fill_value=0)
    values = (inputs.to_numpy(dtype=float) - saved['mean']) / saved['scale']
    x = torch.tensor(values, dtype=torch.float32)
    with torch.no_grad():
        return torch.sigmoid(model(x)).flatten().numpy()
