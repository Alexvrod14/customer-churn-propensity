# Customer Churn Propensity Model

> **Portfolio project with synthetic data.** It builds on the customer segmentation work I did in retail and ecommerce analytics (1x Buyers, Occasional, Avid, Elite) and takes it a step further: predicting which customers are likely to stop buying so marketing can reach them first.

## The business question

Which customers are most likely to stop buying in the next 90 days, and what drives that risk?

## Approach

1. **Features from before the cutoff only:** recency, order frequency, average order value, tenure, email engagement, returns, support contacts, and segment.
2. **Leakage check first:** the raw data includes `account_closed_flag`, which only gets filled in after a customer leaves. With it included, holdout AUC jumps to **0.937**, which is too good to be true. That's the signal it knows the answer, so it's excluded.
3. **Two models compared on a 25% holdout:** a logistic regression (simple and explainable) and a gradient-boosted tree model.
4. **Business framing:** results are ranked into risk deciles, so marketing can see how many churners they'd reach by targeting the top 10% or 20% of customers.
5. **Drivers:** permutation importance shows which inputs the model actually relies on.

## Results (holdout set)

| Model | AUC | Top-decile lift | Churners caught in top 20% |
|---|---|---|---|
| Logistic regression | 0.830 | 3.22× | 52.9% |
| Gradient boosting | 0.824 | 3.21× | 52.8% |

The simpler logistic regression performs as well as the boosted model, so it's the recommendation: it's just as accurate and easier to explain to marketing.

**What it means:** targeting just the riskiest 20% of customers reaches over half of the people about to churn. The top decile churns at 71%, versus a 22% average.

**Top drivers:** fewer orders in the last 12 months and more days since the last order, followed by lower email engagement, more support contacts, and more returns.

![Churn model](output/churn_model.png)

## Run it

```bash
pip install -r requirements.txt
python churn_model.py
```

## Tools

Python · pandas · scikit-learn · matplotlib
