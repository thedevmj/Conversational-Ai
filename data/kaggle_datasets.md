# Bundled Kaggle datasets

These three small, public datasets were imported with
`python scripts/import_kaggle_datasets.py`. The converted CSVs use our
`tag,pattern,response` format; the response text was written for this demo
(the source datasets contain only text + intent labels). Tags are prefixed so
they never collide with the hand-written `intents.json`.

Imported CSV intents use a stricter match threshold (`0.35` vs `0.2` for
`intents.json`), and hand-written intents win exact ties. This prevents noisy
synthetic rows from stealing general questions such as "what are your features".
Generic shop replies were also replaced with intent-specific answers.

| File | Source | License | Raw size | Rows used |
|------|--------|---------|----------|-----------|
| `kaggle_query_intents.csv` | [Query Intent Routing for AI Assistants](https://www.kaggle.com/datasets/teddybrown414/data-for-classifying-intent-of-query) | CC0 1.0 | 4 kB | 91 |
| `kaggle_email_intents.csv` | [Email Intent Classification](https://www.kaggle.com/datasets/yasirali646/email-intent-classification) | MIT | 122 kB | 480 |
| `kaggle_shop_intents.csv` | [intent classifier CSV](https://www.kaggle.com/datasets/kappubhardwaj/intent-classifier-csv) | MIT | 272 kB | 1,520 |

`extra_intents.csv` is a small hand-written example (payment/refund/delivery).

To use only some datasets, set the `CHATBOT_DATASETS` environment variable,
for example:

```powershell
$env:CHATBOT_DATASETS = "intents.json,data/kaggle_query_intents.csv"
```
