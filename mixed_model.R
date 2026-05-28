# ============================================================
# SAM / MedSAM Waterloo analysis - repair dice_ideal + rpd
# ============================================================

library(tidyverse)

results_dir <- "outputs"
selected_dataset <- "slimia"

clean_numeric <- function(x) {
  x %>%
    as.character() %>%
    str_remove_all("\\[|\\]") %>%
    as.numeric()
}

parse_result_filename <- function(path) {
  filename <- basename(path) %>%
    str_remove("\\.csv$") %>%
    str_remove("_allSeeds_results$") %>%
    str_remove("^SAM_")

  # filename after removing prefix:
  # waterloo_sam_vit_b_01ec64_bbox_random_resize_decrease_0.15-0.20
  # waterloo_medsam_vit_b_bbox_random_translation_0.15-0.20

  dataset <- str_extract(filename, "^[^_]+")
  rest <- str_remove(filename, paste0("^", dataset, "_"))

  model <- str_extract(rest, ".*(?=_bbox_)")
  after_bbox <- str_remove(rest, paste0("^", model, "_bbox_"))

  if (after_bbox == "ideal") {
    perturbation_type <- "None"
    level_string <- NA_character_
  } else {
    level_string <- str_extract(after_bbox, "[0-9]+\\.[0-9]+-[0-9]+\\.[0-9]+$")
    perturbation_type <- after_bbox %>%
      str_remove(paste0("_", level_string, "$"))
  }

  tibble(
    source_file = basename(path),
    dataset_from_file = dataset,
    model_from_file = model,
    perturbation_from_file = perturbation_type,
    level_from_file = level_string
  )
}

# ============================================================
# 1. List all allSeeds result files for selected dataset
# ============================================================

files <- list.files(
  path = results_dir,
  pattern = "^SAM_.*_allSeeds_results\\.csv$",
  full.names = TRUE
)

files <- files[
  stringr::str_detect(
    basename(files),
    paste0("^SAM_", selected_dataset, "_(sam|medsam)")
  )
]

file_info <- map_dfr(files, parse_result_filename)

print(file_info)

# ============================================================
# 2. Load all ideal files, one per model
# ============================================================

ideal_files <- files[str_detect(basename(files), "_bbox_ideal_allSeeds_results\\.csv$")]

cat("\nIdeal files found:\n")
print(basename(ideal_files))

df_ideal <- map_dfr(ideal_files, function(f) {
  info <- parse_result_filename(f)

  read_csv(f, show_col_types = FALSE) %>%
    mutate(
      seed = as.character(seed),
      dice = clean_numeric(dice),
      model_from_file = info$model_from_file,
      dataset_from_file = info$dataset_from_file
    ) %>%
    select(
      image_id,
      seed,
      dataset_from_file,
      model_from_file,
      dice_ideal = dice
    )
})

cat("\nIdeal reference summary:\n")
df_ideal %>%
  count(model_from_file) %>%
  print()

# ============================================================
# 3. Load perturbation files only
# ============================================================

perturbation_files <- files[!str_detect(basename(files), "_bbox_ideal_allSeeds_results\\.csv$")]

all_fixed <- map_dfr(perturbation_files, function(f) {
  info <- parse_result_filename(f)

  cat("\nProcessing:", basename(f), "\n")
  cat("Model:", info$model_from_file, "\n")
  cat("Perturbation:", info$perturbation_from_file, "\n")
  cat("Level:", info$level_from_file, "\n")

  df_tmp <- read_csv(f, show_col_types = FALSE) %>%
    mutate(
      seed = as.character(seed),

      dice = clean_numeric(dice),
      iou = clean_numeric(iou),
      nce = clean_numeric(nce),
      nce_percent = clean_numeric(nce_percent),

      source_file = info$source_file,
      dataset_from_file = info$dataset_from_file,
      model_from_file = info$model_from_file,
      perturbation_from_file = info$perturbation_from_file,
      level_from_file = info$level_from_file
    ) %>%
    select(-any_of(c("dice_ideal", "rpd")))

  df_tmp <- df_tmp %>%
    left_join(
      df_ideal,
      by = c(
        "image_id",
        "seed",
        "dataset_from_file",
        "model_from_file"
      )
    ) %>%
    mutate(
      rpd = case_when(
        !is.na(dice_ideal) & dice_ideal > 0 ~
          (dice_ideal - dice) / dice_ideal,
        TRUE ~ NA_real_
      )
    )

  cat("Rows:", nrow(df_tmp), "\n")
  cat("Non-NA dice_ideal:", sum(!is.na(df_tmp$dice_ideal)), "\n")
  cat("Non-NA rpd:", sum(!is.na(df_tmp$rpd)), "\n")

  df_tmp
})

# ============================================================
# 4. Harmonize labels
# ============================================================

df_analysis <- all_fixed %>%
  mutate(
    model_label = case_when(
      model_from_file == "sam_vit_b_01ec64" ~ "SAM",
      model_from_file == "medsam_vit_b" ~ "MedSAM",
      TRUE ~ model_from_file
    ),

    perturbation_type = coalesce(
      as.character(perturbation_type),
      perturbation_from_file
    ),

    perturbation_label = case_when(
      perturbation_from_file == "random_resize_decrease" ~ "Shrink",
      perturbation_from_file == "random_resize_increase" ~ "Expand",
      perturbation_from_file == "random_translation" ~ "Shift",
      TRUE ~ perturbation_from_file
    ),

    level_min = ifelse(
      is.na(level_min),
      as.numeric(str_extract(level_from_file, "^[0-9]+\\.[0-9]+")),
      clean_numeric(level_min)
    ),

    level_max = ifelse(
      is.na(level_max),
      as.numeric(str_extract(level_from_file, "(?<=-)[0-9]+\\.[0-9]+$")),
      clean_numeric(level_max)
    ),

    level_mid = (level_min + level_max) / 2,
    level_label = paste0(round(100 * level_min), "-", round(100 * level_max)),

    model_label = factor(model_label),
    perturbation_label = factor(perturbation_label),
    seed = factor(seed),
    image_id = factor(image_id)
  )

if (!"condition_id" %in% names(df_analysis)) {
  df_analysis <- df_analysis %>%
    mutate(condition_id = image_id)
} else {
  df_analysis <- df_analysis %>%
    mutate(condition_id = factor(condition_id))
}

# ============================================================
# 5. Sanity checks
# ============================================================

cat("\nRows by model:\n")
print(table(df_analysis$model_label, useNA = "ifany"))

cat("\nRows by model and perturbation:\n")
print(table(df_analysis$model_label, df_analysis$perturbation_label, useNA = "ifany"))

cat("\nMissing dice_ideal by model:\n")
df_analysis %>%
  group_by(model_label) %>%
  summarise(
    n = n(),
    missing_dice_ideal = sum(is.na(dice_ideal)),
    missing_rpd = sum(is.na(rpd)),
    .groups = "drop"
  ) %>%
  print()

cat("\nMean Dice sanity check:\n")
df_analysis %>%
  group_by(model_label, perturbation_label, level_label) %>%
  summarise(
    n = n(),
    mean_dice = mean(dice, na.rm = TRUE),
    mean_dice_ideal = mean(dice_ideal, na.rm = TRUE),
    mean_rpd = mean(rpd, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  print(n = 100)

# ============================================================
# 6. Save repaired combined dataset
# ============================================================

output_path <- file.path(
  results_dir,
  paste0("SAM_", selected_dataset, "_SAM_MedSAM_all_perturbations_FIXED.csv")
)

write_csv(df_analysis, output_path)

cat("\nSaved repaired combined dataset at:\n")
cat(output_path, "\n")

# ============================================================
# 7. Mixed models: SAM vs MedSAM
# Requires df_analysis from the previous cleaning/repair block
# ============================================================

library(lme4)
library(lmerTest)
library(emmeans)
library(performance)
library(broom.mixed)

# Keep valid rows only
df_model <- df_analysis %>%
  filter(
    !is.na(dice),
    !is.na(nce),
    !is.na(rpd),
    !is.na(model_label),
    !is.na(perturbation_label),
    !is.na(level_mid)
  ) %>%
  mutate(
    model_label = factor(model_label),
    perturbation_label = factor(perturbation_label),
    seed = factor(seed),
    image_id = factor(image_id),
    condition_id = factor(condition_id)
  )

# Check content before modeling
cat("\nRows used for mixed models:", nrow(df_model), "\n")

cat("\nRows by model:\n")
print(table(df_model$model_label))

cat("\nRows by model and perturbation:\n")
print(table(df_model$model_label, df_model$perturbation_label))

cat("\nLevels:\n")
print(table(df_model$level_label))

# ============================================================
# Publication-ready figures
# ============================================================

library(tidyverse)
library(lme4)
library(lmerTest)
library(emmeans)
library(ggplot2)
library(patchwork)
library(png)
library(tiff)
library(grid)

fig_dir <- file.path(results_dir, "figures_publication")
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)

# ----------------------------
# Global labels and colors
# ----------------------------

model_colors <- c(
  "SAM" = "#1F77B4",
  "MedSAM" = "#D62728"
)

df_fig <- df_model %>%
  mutate(
    model_label = factor(model_label, levels = c("SAM", "MedSAM")),
    perturbation_label = case_when(
      as.character(perturbation_label) %in% c("Resize decrease", "random_resize_decrease") ~ "Shrink",
      as.character(perturbation_label) %in% c("Translation", "random_translation") ~ "Shift",
      as.character(perturbation_label) %in% c("Resize increase", "random_resize_increase") ~ "Expand",
      TRUE ~ as.character(perturbation_label)
    ),
    perturbation_label = factor(
      perturbation_label,
      levels = c("Shrink", "Shift", "Expand")
    ),
    level_percent = 100 * level_mid
  )

# ----------------------------
# Helper: summary plot
# ----------------------------

plot_metric_vs_level <- function(data, metric, y_label, file_prefix) {

  summary_df <- data %>%
    group_by(
      perturbation_label,
      model_label,
      level_label
    ) %>%
    summarise(
      mean_value = mean(.data[[metric]], na.rm = TRUE),
      sd_value = sd(.data[[metric]], na.rm = TRUE),
      n = n(),
      se = sd_value / sqrt(n),
      ci_low = mean_value - qt(0.975, df = n - 1) * se,
      ci_high = mean_value + qt(0.975, df = n - 1) * se,
      .groups = "drop"
    )

  if (metric %in% c("dice", "nce", "rpd")) {
    summary_df <- summary_df %>%
      mutate(
        mean_value = 100 * mean_value,
        ci_low = 100 * ci_low,
        ci_high = 100 * ci_high
      )
  }

  # ordered factor for correct plotting order
  summary_df <- summary_df %>%
    mutate(
      level_label = factor(
        level_label,
        levels = c(
          "0-5",
          "5-10",
          "10-15",
          "15-20",
          "20-25"
        )
      )
    )

  p <- ggplot(
    summary_df,
    aes(
      x = level_label,
      y = mean_value,
      color = model_label,
      group = model_label
    )
  ) +
    geom_line(linewidth = 0.8) +
    geom_point(size = 2.2) +
    geom_errorbar(
      aes(ymin = ci_low, ymax = ci_high),
      width = 0.15,
      linewidth = 0.5
    ) +
    facet_wrap(~ perturbation_label, nrow = 1) +
    scale_color_manual(
      values = model_colors,
      name = "Model"
    ) +
    theme_bw(base_size = 11) +
    labs(
      x = "Perturbation level (%)",
      y = y_label
    ) +
    theme(
      legend.position = "top",
      strip.background = element_rect(
        fill = "grey95",
        color = "grey70"
      ),
      panel.grid.minor = element_blank()
    )

  ggsave(
    file.path(fig_dir, paste0(file_prefix, ".png")),
    p,
    width = 8.5,
    height = 3.4,
    dpi = 300
  )

  ggsave(
    file.path(fig_dir, paste0(file_prefix, ".pdf")),
    p,
    width = 8.5,
    height = 3.4
  )

  return(p)
}

# ----------------------------
# 1. Dice vs perturbation level
# ----------------------------

p_dice <- plot_metric_vs_level(
  data = df_fig,
  metric = "dice",
  y_label = "Dice (%)",
  file_prefix = paste0(selected_dataset, "_dice_vs_level")
)

# ----------------------------
# 2. RPD vs perturbation level
# ----------------------------

p_rpd <- plot_metric_vs_level(
  data = df_fig,
  metric = "rpd",
  y_label = "Relative performance drop (%)",
  file_prefix = paste0(selected_dataset, "_rpd_vs_level")
)

# ----------------------------
# 3. NCE vs perturbation level
# ----------------------------

p_nce <- plot_metric_vs_level(
  data = df_fig,
  metric = "nce",
  y_label = "Normalized correction effort (%)",
  file_prefix = paste0(selected_dataset, "_nce_vs_level")
)


# ============================================================
# Main model: RPD
# ============================================================

model_rpd <- lmer(
  rpd ~ model_label * perturbation_label * level_mid +
    (1 | condition_id) +
    (1 | seed),
  data = df_model
)

cat("\n===== MODEL RPD: SAM vs MedSAM =====\n")
print(summary(model_rpd))
print(anova(model_rpd))
print(check_singularity(model_rpd))

# ============================================================
# Secondary model: NCE
# ============================================================

model_nce <- lmer(
  nce ~ model_label * perturbation_label * level_mid +
    (1 | condition_id) +
    (1 | seed),
  data = df_model
)

cat("\n===== MODEL NCE: SAM vs MedSAM =====\n")
print(summary(model_nce))
print(anova(model_nce))
print(check_singularity(model_nce))

# ============================================================
# Secondary model: Dice
# ============================================================

model_dice <- lmer(
  dice ~ model_label * perturbation_label * level_mid +
    (1 | condition_id) +
    (1 | seed),
  data = df_model
)

cat("\n===== MODEL DICE: SAM vs MedSAM =====\n")
print(summary(model_dice))
print(anova(model_dice))
print(check_singularity(model_dice))

# ============================================================
# Simpler fallback model if the full one is singular
# ============================================================

model_rpd_simple <- lmer(
  rpd ~ model_label * perturbation_label + model_label * level_mid +
    (1 | condition_id) +
    (1 | seed),
  data = df_model
)

cat("\n===== SIMPLER MODEL RPD =====\n")
print(summary(model_rpd_simple))
print(anova(model_rpd_simple))
print(check_singularity(model_rpd_simple))

# ============================================================
# Post-hoc comparisons
# ============================================================

# Compare SAM vs MedSAM overall
emm_model <- emmeans(
  model_rpd,
  pairwise ~ model_label
)

cat("\n===== EMMeans: model effect =====\n")
print(emm_model)

# Compare SAM vs MedSAM within each perturbation type
emm_model_by_perturbation <- emmeans(
  model_rpd,
  pairwise ~ model_label | perturbation_label
)

cat("\n===== EMMeans: model within perturbation type =====\n")
print(emm_model_by_perturbation)

# Compare perturbation types within each model
emm_perturbation_by_model <- emmeans(
  model_rpd,
  pairwise ~ perturbation_label | model_label
)

cat("\n===== EMMeans: perturbation type within model =====\n")
print(emm_perturbation_by_model)

# Compare slopes of degradation by model
emm_slopes_model <- emtrends(
  model_rpd,
  pairwise ~ model_label,
  var = "level_mid"
)

cat("\n===== Slopes by model =====\n")
print(emm_slopes_model)

# Compare slopes by perturbation type and model
emm_slopes_model_by_perturbation <- emtrends(
  model_rpd,
  pairwise ~ model_label | perturbation_label,
  var = "level_mid"
)

cat("\n===== Slopes: SAM vs MedSAM within perturbation type =====\n")
print(emm_slopes_model_by_perturbation)

# ============================================================
# Save model outputs
# ============================================================

write_csv(
  tidy(model_rpd, effects = "fixed"),
  file.path(results_dir, paste0("model_", selected_dataset, "_SAM_MedSAM_rpd_fixed_effects.csv"))
)

write_csv(
  tidy(model_nce, effects = "fixed"),
  file.path(results_dir, paste0("model_", selected_dataset, "_SAM_MedSAM_nce_fixed_effects.csv"))
)

write_csv(
  tidy(model_dice, effects = "fixed"),
  file.path(results_dir, paste0("model_", selected_dataset, "_SAM_MedSAM_dice_fixed_effects.csv"))
)

write_csv(
  as.data.frame(emm_model$emmeans),
  file.path(results_dir, paste0("emmeans_", selected_dataset, "_model_overall.csv"))
)

write_csv(
  as.data.frame(emm_model$contrasts),
  file.path(results_dir, paste0("contrasts_", selected_dataset, "_SAM_vs_MedSAM_overall.csv"))
)

write_csv(
  as.data.frame(emm_model_by_perturbation$contrasts),
  file.path(results_dir, paste0("contrasts_", selected_dataset, "_SAM_vs_MedSAM_by_perturbation.csv"))
)

write_csv(
  as.data.frame(emm_slopes_model_by_perturbation$contrasts),
  file.path(results_dir, paste0("contrasts_", selected_dataset, "_SAM_vs_MedSAM_slopes_by_perturbation.csv"))
)

print("end analysis")

print("Descriptive data")
print("##################")

# ============================================================
# LaTeX publication-ready Dice table
# ============================================================

library(tidyverse)
library(knitr)

dice_table <- df_analysis %>%
  mutate(
    model_label = case_when(
      str_detect(model, regex("medsam", ignore_case = TRUE)) ~ "MedSAM",
      TRUE ~ "SAM"
    ),

    perturbation_label = case_when(
      as.character(perturbation_type) == "random_resize_decrease" ~ "Shrink",
      as.character(perturbation_type) == "random_resize_increase" ~ "Expand",
      as.character(perturbation_type) == "random_translation" ~ "Shift",
      TRUE ~ as.character(perturbation_type)
    ),

    dice_percent = 100 * dice,

    level_label = paste0(
      round(100 * level_min),
      "-",
      round(100 * level_max)
    )
  ) %>%
  group_by(
    perturbation_label,
    level_label,
    model_label
  ) %>%
  summarise(
    mean_dice = mean(dice_percent, na.rm = TRUE),
    sd_dice = sd(dice_percent, na.rm = TRUE),

    n = n(),

    se = sd_dice / sqrt(n),

    ci_low = mean_dice - qt(0.975, df = n - 1) * se,
    ci_high = mean_dice + qt(0.975, df = n - 1) * se,

    .groups = "drop"
  ) %>%
  mutate(
    formatted = sprintf(
      "%.1f (%.1f) [%.1f, %.1f]",
      mean_dice,
      sd_dice,
      ci_low,
      ci_high
    )
  ) %>%
  select(
    `Perturbation type` = perturbation_label,
    `Level (%)` = level_label,
    model_label,
    formatted
  ) %>%
  pivot_wider(
    names_from = model_label,
    values_from = formatted
  ) %>%
  arrange(
    `Perturbation type`,
    `Level (%)`
  )

# ============================================================
# Remove repeated perturbation labels
# ============================================================

dice_table$`Perturbation type` <- ifelse(
  duplicated(dice_table$`Perturbation type`),
  "",
  dice_table$`Perturbation type`
)

# ============================================================
# Generate LaTeX table
# ============================================================

latex_table <- knitr::kable(
  dice_table,
  format = "latex",
  booktabs = TRUE,
  longtable = FALSE,
  escape = TRUE,
  align = c("l", "c", "c", "c"),
  caption = paste(
    "Dice performance of SAM and MedSAM across perturbation",
    "types and perturbation levels.",
    "Values are reported as mean (SD) [95\\% CI] in percentage."
  )
)

cat(latex_table)

writeLines(
  latex_table,
  file.path(
    results_dir,
    paste0(
      "table_",
      selected_dataset,
      "_dice_sam_vs_medsam.tex"
    )
  )
)