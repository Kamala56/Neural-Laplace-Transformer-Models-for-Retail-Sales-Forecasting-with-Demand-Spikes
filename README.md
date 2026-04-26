# Neural-Laplace-Transformer-Models-for-Retail-Sales-Forecasting-with-Demand-Spikes
This repository contains the code and data used in an MSc Data Science project on daily retail sales forecasting with demand spikes.
The raw SuperStore orders data are transformed from transaction-level records into a clean daily sales time series, with missing dates filled and multiple time-based features engineered (day of week, month, day of year, weekend/Q4 flags, lags and moving averages).

The main model is a Neural Laplace–Transformer architecture (LaplaceSalesNet) implemented in PyTorch. It uses a spectrally normalised encoder, a time-aware Transformer block, and a decoder to predict daily sales from engineered features. The pipeline includes a chronological 70/15/15 train–validation–test split, MinMax scaling, early stopping, and checkpointing of the best model.
