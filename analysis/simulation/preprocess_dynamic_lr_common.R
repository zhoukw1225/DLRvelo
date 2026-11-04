library(readxl)
library(dplyr)

get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg[1]), winslash = "/", mustWork = TRUE)))
  }
  if (!is.null(sys.frames()[[1]]$ofile)) {
    return(dirname(normalizePath(sys.frames()[[1]]$ofile, winslash = "/", mustWork = TRUE)))
  }
  normalizePath(getwd(), winslash = "/", mustWork = TRUE)
}

sim_script_dir <- get_script_dir()
sim_cccvelo_dir <- normalizePath(
  file.path(sim_script_dir, "..", ".."), winslash = "/", mustWork = TRUE
)
source(file.path(sim_script_dir, "code.R"))

sim_candidate_lr_names <- unlist(lapply(
  paste0("Lig", 1:5),
  function(ligand) paste0(ligand, "_", paste0("Rec", 1:2))
))
sim_lr_ligand <- rep(paste0("Lig", 1:5), each = 2)
sim_lr_receptor <- rep(paste0("Rec", 1:2), times = 5)
sim_lr_link <- data.frame(
  ligand = c("Lig1", "Lig3", "Lig3", "Lig4", "Lig5"),
  receptor = c("Rec1", "Rec1", "Rec2", "Rec2", "Rec1")
)
sim_tftg_link <- data.frame(
  TF = c("TF1", "TF1", "TF2", "TF2", "TF3", "TF3"),
  TG = c("TG1", "TG2", "TG1", "TG2", "TG3", "TG4")
)
sim_tf_lr_mask <- matrix(
  c(
    1,0,0,0,1,0,0,0,1,0,
    1,0,0,0,1,1,0,1,1,0,
    0,0,0,0,0,1,0,1,0,0
  ),
  nrow = 10, ncol = 3,
  dimnames = list(sim_candidate_lr_names, paste0("TF", 1:3))
)

sim_truth_files <- c(
  "Ligand_concentration.csv",
  "LR_state_groundtruth.csv",
  "LR_velocity_groundtruth.csv",
  "LR_input_raw.csv",
  "LR_input_eta.csv",
  "TF_velocity_groundtruth.csv",
  "TG_velocity_groundtruth.csv",
  "TF_state_deterministic.csv",
  "TG_state_deterministic.csv",
  "TF_state_observed.csv",
  "TG_state_observed.csv",
  "LR_pairs.csv",
  "metadata_dynamic_lr.json"
)

write_sim_static_scores <- function(exprMat, locaMat, score_path) {
  distance <- as.matrix(dist(locaMat))
  diag(distance) <- 1
  inverse_distance <- 1 / distance
  pair_score <- matrix(
    0, nrow = ncol(exprMat), ncol = length(sim_candidate_lr_names),
    dimnames = list(colnames(exprMat), sim_candidate_lr_names)
  )
  for (lr_index in seq_along(sim_candidate_lr_names)) {
    ligand <- as.numeric(exprMat[sim_lr_ligand[lr_index], ])
    receptor <- as.numeric(exprMat[sim_lr_receptor[lr_index], ])
    pair_score[, lr_index] <- receptor * as.numeric(ligand %*% inverse_distance)
  }

  if (dir.exists(score_path)) {
    unlink(score_path, recursive = TRUE)
  }
  dir.create(score_path, recursive = TRUE, showWarnings = FALSE)
  for (cell_index in seq_len(nrow(pair_score))) {
    score_matrix <- t(sweep(sim_tf_lr_mask, 1, pair_score[cell_index, ], `*`))
    write.table(
      score_matrix,
      file = file.path(score_path, paste0(rownames(pair_score)[cell_index], "_TFLR_score.csv")),
      sep = ",", row.names = FALSE, col.names = TRUE
    )
  }
}

preprocess_dynamic_lr_geometry <- function(geometry) {
  dataset_name <- paste0("dynamic_lr_", geometry)
  data_root <- file.path(sim_cccvelo_dir, "simulationData", "data", dataset_name)
  output_root <- file.path(sim_cccvelo_dir, "simulationData", "newInput", dataset_name)
  if (!dir.exists(data_root)) {
    stop(paste("MATLAB output directory does not exist:", data_root))
  }

  slide_ids <- list.files(data_root, pattern = "^slide_[0-9]+$", full.names = FALSE)
  if (length(slide_ids) == 0) {
    stop(paste("No slide directories found under", data_root))
  }

  for (slide_id in slide_ids) {
    message("Simulation preprocessing ", dataset_name, "/", slide_id)
    input_ls <- prepare_input_newdata(data_root, slide_id)
    exprMat <- input_ls$exprMat
    locaMat <- input_ls$locaMat
    TF_act <- input_ls$TF_act
    psdVal <- input_ls$psdVal
    LRTF_para <- as.matrix(input_ls$LRTF_para)
    TFTG_para <- as.matrix(input_ls$TFTG_para)

    if (!identical(dim(LRTF_para), c(21L, 3L))) {
      stop("LR-TF_parameters.xlsx must be 21-by-3: 10 V1, 10 K1, one beta row.")
    }
    if (!identical(dim(TFTG_para), c(7L, 4L))) {
      stop("TF-TG_parameters.xlsx must be 7-by-4: 3 V2, 3 K2, one gamma row.")
    }

    output_path <- file.path(output_root, slide_id)
    dir.create(output_path, recursive = TRUE, showWarnings = FALSE)
    write_sim_static_scores(exprMat, locaMat, file.path(output_path, "TFLR_score"))

    write.table(exprMat, file.path(output_path, "raw_expression_mtx.csv"),
                sep = ",", row.names = TRUE, col.names = TRUE)
    write.table(TF_act, file.path(output_path, "TF_activity_groundtruth_mtx.csv"),
                sep = ",", row.names = TRUE, col.names = TRUE)
    write.table(locaMat, file.path(output_path, "cell_location.csv"),
                sep = ",", row.names = TRUE, col.names = TRUE)
    write.table(psdVal, file.path(output_path, "pseudotime_value.csv"),
                sep = ",", row.names = TRUE, col.names = TRUE)
    write.table(sim_lr_link, file.path(output_path, "LR_links.csv"),
                sep = ",", row.names = FALSE, col.names = TRUE)
    write.table(sim_tftg_link, file.path(output_path, "TFTG_links.csv"),
                sep = ",", row.names = FALSE, col.names = TRUE)
    write.table(LRTF_para, file.path(output_path, "LRTF_paras.csv"),
                sep = ",", row.names = FALSE, col.names = TRUE)
    write.table(TFTG_para, file.path(output_path, "TFTG_paras.csv"),
                sep = ",", row.names = FALSE, col.names = TRUE)

    matlab_slide <- file.path(data_root, slide_id)
    for (filename in sim_truth_files) {
      source_path <- file.path(matlab_slide, filename)
      if (!file.exists(source_path)) {
        stop(paste("Missing MATLAB dynamic truth file:", source_path))
      }
      copied <- file.copy(source_path, file.path(output_path, filename), overwrite = TRUE)
      if (!copied) {
        stop(paste("Could not copy", source_path))
      }
    }
  }
}
