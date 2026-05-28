# ============================================================
# Prompting strategies descriptive table
# Dataset-specific, strict matching
# ============================================================

library(tidyverse)
library(knitr)

results_dir <- "outputs"
selected_dataset <- "waterloo"   # "waterloo", "slimia", "ISIC"

clean_numeric <- function(x) {
  x %>%
    as.character() %>%
    str_remove_all("\\[|\\]") %>%
    as.numeric()
}

all_csv <- list.files(
  path = results_dir,
  pattern = "\\.csv$",
  full.names = TRUE
)

files <- all_csv[
  str_detect(
    basename(all_csv),
    paste0("^SAM_", selected_dataset, "_(sam|medsam)")
  ) &
    str_detect(
      basename(all_csv),
      "allSeeds_results\\.csv$"
    ) &
    str_detect(
      basename(all_csv),
      "naive_0|naive_1|point_based|bbox_mean_bbox|bbox_agnostic|bbox_ideal"
    )
]

cat("Selected files:\n")
print(basename(files))

if (length(files) == 0) {
  stop("No files found. Check results_dir and selected_dataset.")
}

df_prompt <- map_dfr(files, function(f) {

  filename <- basename(f)

  model_label <- case_when(
    str_detect(filename, "_medsam_vit_b_") ~ "MedSAM",
    str_detect(filename, "_sam_vit_b_01ec64_") ~ "SAM",
    TRUE ~ "Unknown"
  )

  strategy <- case_when(
    str_detect(filename, "_bbox_ideal_") ~ "Ideal bbox",
    str_detect(filename, "_naive_0_") ~ "Naive 0",
    str_detect(filename, "_naive_1_") ~ "Naive 1",
    str_detect(filename, "_point_based_") ~ "Point prompt",
    str_detect(filename, "_bbox_mean_bbox_") ~ "Mean bbox",
    str_detect(filename, "_bbox_agnostic_") ~ "Agnostic bbox",
    TRUE ~ "Unknown"
  )

  read_csv(f, show_col_types = FALSE) %>%
    mutate(
      source_file = filename,
      model_label = model_label,
      strategy = strategy,
      dice = clean_numeric(dice),
      nce = clean_numeric(nce),
      iou = clean_numeric(iou)
    )
})

cat("\nRows by strategy and model:\n")
print(table(df_prompt$strategy, df_prompt$model_label))

summary_prompt <- df_prompt %>%
  group_by(strategy, model_label) %>%
  summarise(
    n = n(),

    mean_dice = 100 * mean(dice, na.rm = TRUE),
    sd_dice = 100 * sd(dice, na.rm = TRUE),
    se_dice = sd_dice / sqrt(n),
    ci_low_dice = mean_dice - qt(0.975, df = n - 1) * se_dice,
    ci_high_dice = mean_dice + qt(0.975, df = n - 1) * se_dice,

    mean_nce = 100 * mean(nce, na.rm = TRUE),
    sd_nce = 100 * sd(nce, na.rm = TRUE),
    se_nce = sd_nce / sqrt(n),
    ci_low_nce = mean_nce - qt(0.975, df = n - 1) * se_nce,
    ci_high_nce = mean_nce + qt(0.975, df = n - 1) * se_nce,

    .groups = "drop"
  ) %>%
  mutate(
    Dice = sprintf(
      "%.1f (%.1f) [%.1f, %.1f]",
      mean_dice, sd_dice, ci_low_dice, ci_high_dice
    ),
    NCE = sprintf(
      "%.1f (%.1f) [%.1f, %.1f]",
      mean_nce, sd_nce, ci_low_nce, ci_high_nce
    )
  )

table_prompt <- summary_prompt %>%
  select(
    Strategy = strategy,
    Model = model_label,
    Dice,
    NCE
  ) %>%
  arrange(
    factor(
      Strategy,
      levels = c(
        "Empty mask",
        "Full mask",
        "Point prompt",
        "Agnostic bbox",
        "Mean bbox",
        "Ideal bbox"
      )
    ),
    Model
  )

latex_table <- knitr::kable(
  table_prompt,
  format = "latex",
  booktabs = TRUE,
  longtable = FALSE,
  escape = TRUE,
  align = c("l", "c", "c", "c"),
  caption = paste(
    "Descriptive segmentation performance across prompting strategies.",
    "Values are reported as mean (SD) [95\\% CI] in percentage."
  )
)

cat(latex_table)

writeLines(
  latex_table,
  file.path(
    results_dir,
    paste0("table_", selected_dataset, "_prompting_strategies.tex")
  )
)