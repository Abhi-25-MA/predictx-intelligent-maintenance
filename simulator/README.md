# PredictX Sensor Simulator

The sensor simulator generates synthetic equipment sensor observations to demonstrate how PredictX could process incoming sensor data.

## Purpose

NASA C-MAPSS FD001 is a historical simulated dataset. The simulator provides an additional demonstration of how a predictive-maintenance pipeline could process sequential sensor observations.

## Features

- Generates sequential equipment cycles
- Produces 21 simulated sensor values
- Adds controlled noise
- Simulates gradual sensor degradation
- Sends accumulated observations through the PredictX prediction pipeline
- Produces RUL, anomaly and risk predictions

## Run

From the project root:

```bash
python simulator/sensor_simulator.py