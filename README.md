# Body Copilot

- [Final two-stage next-day reminder model and architecture diagrams](experiments/final_next_day_workout/README.md) includes model code, wear-based rest labeling, and evaluation on 4,025 labeled days.

- [Shared recorded-start baseline](Body_Copilot_GitHub_Starter/README.md): the existing team notebook and saved models.
- [Four-hour workout-window experiment](experiments/four_hour_windows/README.md): runnable preparation and daily retraining from the original LifeSnaps CSVs, with the latest conditional timing comparison.

- [Three-hour next-day workout forecast](experiments/next_day_workout/README.md) uses OpenMHC-XS to predict a workout day, choose a three-hour window, and recommend one hour inside it. [Class slides with speaker notes](experiments/next_day_workout/presentation/Body_Copilot_Three_Hour_Class_Presentation.pptx).

These projects use different targets and evaluation units. Their scores should not be compared directly. Raw data and participant-level feature/prediction tables are shared separately from this repository.
