# How the two Body Copilot models make a prediction

Both diagrams follow the same synthetic example through the fitted models. The person recorded a 5–6 p.m. workout every Monday, Wednesday and Friday for eight weeks. We forecast the following Monday. The split thresholds, leaf contributions and probabilities come from the trained estimators. Displayed values are rounded.

## Model 1 — Will this person work out tomorrow?

```mermaid
flowchart TD
    A["13 daily features from workout history and the target weekday"]
    A --> B["Tree 1 tests the 7-day workout rate"]
    A --> C["Trees 2–100 test the same row using their own splits"]
    B -->|"0.444 ≤ 0.528"| D["Tree 1 tests the number of known days in the past week"]
    D -->|"7 > 1.5"| E["Tree 1 tests the historical Monday workout rate"]
    E -->|"0.900 > 0.472"| F["Selected leaf adds +0.0322"]
    F --> G["Add one score per tree to the starting log-odds"]
    C --> G
    G --> H["−0.464 + 0.760 = 0.296"]
    H --> I["Sigmoid gives a 57.4% workout probability"]
    I -->|"At or above 47.42%, as in this example"| J["Run Model 2"]
    I -->|"Below cutoff"| K["Send no time recommendation"]
```

The daily classifier contains **100 boosted regression trees with 9 leaves per tree**. It uses a learning rate of **0.06** and requires at least **60 training days per leaf**. During training, each successive tree learns a correction that reduces binary log loss. At prediction time, the day follows one path through each tree. The leaf scores shown already include the learning-rate adjustment.

## Model 2 — Which hour should we recommend?

```mermaid
flowchart TD
    A["Model 1 predicts a workout"]
    A --> B["Build 24 rows, each with 97 features for one candidate hour"]
    B --> C["Score each row with the same 120 trees"]
    C --> D["Example row for 5 p.m."]
    D --> E["Tree 1 tests the 28-day workout rate at this hour"]
    E -->|"0.371 > 0.217"| F["Further splits use nearby hours, yesterday at 5 p.m. and past Mondays"]
    F --> G["Tree 1 adds +0.3378 to the 5 p.m. score"]
    G --> H["Sum all 120 leaf scores and the starting log-odds"]
    H --> I["−2.496 + 2.297 = −0.199"]
    I --> J["Sigmoid gives a 45.0% probability for 5–6 p.m."]
    C --> K["Obtain probabilities for the other 23 hours"]
    J --> L["Sum the hourly scores in each of 22 consecutive three-hour windows"]
    K --> L
    L --> M["4–7 p.m. has the largest sum"]
    M --> N["Recommend its highest-scoring hour, 5–6 p.m."]
```

The hourly classifier contains **120 boosted regression trees with 15 leaves per tree**. Its learning rate is **0.08**, with at least **75 training hour-rows per leaf**. It uses the same fitted ensemble for every candidate hour. The 45.0% score can win because the recommendation uses the relative ranking of hours inside the selected window.

[View drawings of the fitted trees](../README.md#model-architecture)
