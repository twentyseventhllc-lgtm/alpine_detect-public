# Detectors

- `detector_10cm.pt`: for the 10 cm glacier flights. `detector_25cm.pt`: for the 25 cm countrywide photos. Both are PyTorch files; the network is defined in `../code/net/model/net.py`.
- The `_limits.json` files hold the score limits and how many spots per km2 each limit gives.
- Trained on painted bodies and pieces of clothing on real glacier photos, not on real remains.
