# Forecasting the Future 2026

![Python](https://img.shields.io/badge/python-3-blue)
![Bridgewater x Global Citizen](https://img.shields.io/badge/Bridgewater%20x%20Global%20Citizen-2026-0b3d91)
[![Submission](https://img.shields.io/badge/submission-PDF-lightgrey)](SanjayG%20-%20Forecasting%20the%20Future%202026%20Submission.pdf)

My entry to the Bridgewater Associates x Global Citizen forecasting competition: 12 probabilistic forecasts on how artificial intelligence and modern mercantilism will reshape trade, policy, and markets. The [submission](SanjayG%20-%20Forecasting%20the%20Future%202026%20Submission.pdf) contains the forecasts, the thesis connecting them, and an appendix on method. This repo holds the models behind most of the probabilities.

> **Note on AI use:** I chose the models, their design, and their parameters. The code and graphs were produced by Claude Code.

## Forecasts

- **F1:** There is a 45% chance of professional and business services employment falling below its fixed pre-2020 (2010–2019) trend for at least 12 consecutive months at some point before end-2035.
- **F2:** There is a 55% chance that, conditional on a significant financial-stress event defined as a National Financial Conditions Index (NFCI) greater than 1.0, a Warsh-led Federal Reserve does not deploy balance-sheet intervention within two quarters of onset.
- **F3:** There is a 30% chance that, before the end of 2028, the aggregate trailing-4-quarter capex YoY growth across Microsoft, Alphabet, Amazon, and Meta falls below 10% for at least two consecutive quarters.
- **F4:** There is a 94% chance that the United States announces at least one new advanced-node semiconductor export-control action targeting sub-5nm logic, advanced fabrication tools, or High Bandwidth Memory technology towards China before the end of 2027.
- **F5:** There is a 78% chance the US 10-year Treasury Inflation-Protected Securities yield averages above 1.75% over calendar years 2026–2028.
- **F6:** There is an 80% chance US data-center electricity demand growth outpaces grid capacity additions through 2028, sustaining elevated wholesale power prices in the major data-center hubs.
- **F7:** There is a 98% chance USD/CNY does not break past 7.80 on a sustained basis at any point through end-2030.
- **F8:** There is a 52% chance that China's non-financial-sector debt/GDP does not exceed 320% beyond two consecutive quarters through end-2032.
- **F9:** There is a 94% chance that China's official foreign exchange reserves remain above $2,674 billion (no greater than a 20% decline from their high in the previous three years) through end-2030.
- **F10:** There is a 16% chance that China achieves volume indigenous production of 5nm-class logic, defined as TSMC-N5 density-equivalent or 100k wafer-starts per month for at least 3 months, by SMIC/Huawei before the end of 2028.
- **F11:** There is an 84% chance that China's general-public-budget deficit-to-tax-revenue ratio exceeds 40% in any year 2026–2028.
- **F12:** There is a 9% chance that China onshore corporate bond defaults exceed 60 defaulting issuers in calendar year 2027.

## Thesis

- **The contrarian aspect:** The market has the fragility backwards. It prices the US AI boom as the sturdy, self-financing story and China's debt-laden build-out as the coming crisis. We argue the reverse through 2028: China's debt is the absorbable kind, while the US carries the mispriced, credit-financed fragility.
- **Why the US is fragile:** AI is capital-intensive and labor-light, so unlike a factory it does not yet pay for itself and must be continuously refinanced from outside. With ~$700bn spent and the global savings glut reversing, capital is getting scarce and expensive exactly as this un-self-financing bet comes due, turning disappointing returns into a financial problem before a productivity one.
- **The earliest tell is white-collar labor:** Professional and business services employment falling below trend signals displacement without the offsetting new work past tech cycles produced: the cost of the AI transition arriving without the benefit.
- **Why the Fed won't help this time:** The market assumes the post-2008 reflex (cut rates, expand the balance sheet). A Warsh-led Fed is unlikely to deploy the balance-sheet backstop that actually contains modern crises, sharpening the strain rather than cushioning it.
- **Why China absorbs rather than breaks:** China rhymes with post-bubble Japan: high domestic savings, debt owed inward and trapped behind capital controls, so it grinds into stagnation rather than detonating into crisis. Real but managed stress, not the acute blowup the market prices.
- **The escalation loop:** A straining US facing a durable China escalates on the one axis it controls, chips. But each export-control tightening pushes China harder into self-sufficiency (SMIC/Huawei), which, if it succeeds even partially, proves the durability and invites still tighter controls: a mercantilist ratchet neither side can stop.
- **The resolution and the bet:** By end-2028 the split is US acute fragility (credit, rates, politics) vs. China chronic drag (demographics, deflation, stagnation), but neither consensus bet lands. China's debt blowup doesn't arrive, and the US productivity payoff comes late if at all. The investment implication is resilience over concentration: step back from the crowded US-AI-equity trade, avoid the China-crisis short, and move toward real assets and geographic spread.

## Repository Contents

| File | Forecast |
|---|---|
| `SanjayG - Forecasting the Future 2026 Submission.pdf` | Full submission |
| `Model Code/forecast1.py` | F1: professional and business services employment vs. trend |
| `Model Code/forecast2.py` | F2: Fed balance-sheet response under financial stress (conditional) |
| `Model Code/forecast3.py` | F3: hyperscaler capex growth |
| `Model Code/forecast4.py` | F4: US export-control actions on advanced chips |
| `Model Code/forecast7.py` | F7: USD/CNY durability (GBM and Merton jump-diffusion) |
| `Model Code/forecast8.py` | F8: China debt/GDP trajectory |
| `Model Code/forecast9.py` | F9: China FX reserve durability |
| `Model Code/forecast 10.py` | F10: China indigenous 5nm production (judgment forecast) |
| `Model Code/forecast11.py` | F11: China budget deficit to tax revenue |
| `Model Code/forecast12.py` | F12: China onshore corporate bond defaults |

F5 and F6 have no script in this repo. The headers inside some scripts use an earlier draft's numbering; the file names match the final F-numbers above.

## Usage

```bash
pip install numpy pandas scipy statsmodels matplotlib requests
python "Model Code/forecast7.py"
```

Some scripts download their data when they run. Others expect a local `data/` folder that isn't included here.
