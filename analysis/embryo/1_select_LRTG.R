library(Seurat)
library(dplyr)
library(jsonlite)

rm(list = ls())
gc()

args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args, value = TRUE)
source_files <- vapply(sys.frames(), function(frame) {
  if (is.null(frame$ofile)) "" else as.character(frame$ofile[1])
}, character(1))
source_files <- source_files[nzchar(source_files)]
script_path <- if (length(file_arg)) {
  sub("^--file=", "", file_arg[1])
} else if (length(source_files)) {
  tail(source_files, 1)
} else {
  ""
}
script_dir <- if (nzchar(script_path)) {
  dirname(normalizePath(script_path, winslash = "/"))
} else {
  normalizePath(getwd(), winslash = "/")
}
workspace_dir <- normalizePath(file.path(script_dir, "..", ".."), winslash = "/")
input_rds <- Sys.getenv("CCCVELO_EMBRYO_RDS", file.path(script_dir, "data", "E8.5_rep1_201104_12_precessed.rds"))
output_dir <- Sys.getenv("CCCVELO_DATA_DIR", file.path(script_dir, "data", "processed"))
database_dir <- file.path(workspace_dir, "resources", "databases")

source(file.path(workspace_dir, "resources", "R", "preprocess_code.R"))
if (!file.exists(input_rds)) stop("Embryo RDS not found: ", input_rds)

ser_obj <- readRDS(input_rds)
ser_obj$Cluster <- ser_obj@meta.data$cell_state
ser_obj$Cluster <- gsub("Presomitic mesoderm \\(PSM\\)", "PSM", ser_obj$Cluster)
ser_obj$Cluster <- gsub("Neuromesodermal Progenitors ", "NMPs", ser_obj$Cluster)
ser_obj$Cluster <- gsub("Secondary heart field \\(SHF\\)", "SHF", ser_obj$Cluster)
Idents(ser_obj) <- ser_obj$Cluster

ct_num <- table(ser_obj$Cluster)
keep_ct <- names(ct_num[ct_num >= 20])
ser_obj <- ser_obj[, ser_obj$Cluster %in% keep_ct]
ser_obj <- SCTransform(ser_obj, assay = "Spatial", verbose = FALSE)

seed <- 10  # TODO: 需要自行替换随机种子。
norm.matrix <- as.matrix(GetAssayData(ser_obj, "data", "SCT"))
exprMat.Impute <- run_Imputation(exprMat = norm.matrix, use.seed = TRUE, seed = seed)
sub_anno <- data.frame(Barcode = colnames(ser_obj), Cluster = ser_obj$Cluster)
sub_loca <- data.frame(x = ser_obj$x, y = ser_obj$y)
rownames(sub_loca) <- colnames(ser_obj)

Databases <- list(
  LigRecDB = read.csv(file.path(database_dir, "LigRecDB.csv"), stringsAsFactors = FALSE),
  RecTFDB = read.csv(file.path(database_dir, "RecTFDB.csv"), stringsAsFactors = FALSE),
  TFTGDB = read.csv(file.path(database_dir, "TFTGDB.csv"), stringsAsFactors = FALSE)
)
quan.cutoff <- 0.98
Databases$RecTFDB <- Databases$RecTFDB %>%
  .[.$score > quantile(.$score, quan.cutoff), ] %>%
  distinct(source, target)
Databases$LigRecDB <- Databases$LigRecDB %>%
  distinct(source, target) %>%
  filter(target %in% Databases$RecTFDB$source)
Databases$TFTGDB <- Databases$TFTGDB %>%
  distinct(source, target) %>%
  filter(source %in% Databases$RecTFDB$target)

LRTG_list <- select_LRTG(
  ser_obj, Databases,
  log.gc = 0.4, p_val_adj = 0.05, pct.ct = 0.05, expr.ct = 0.05
)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

write_json(LRTG_list[["TGs_list"]], file.path(output_dir, "TGs_list.json"), pretty = TRUE, auto_unbox = TRUE)
write_json(LRTG_list[["Ligs_expr_list"]], file.path(output_dir, "Ligs_list.json"), pretty = TRUE, auto_unbox = TRUE)
write_json(LRTG_list[["Recs_expr_list"]], file.path(output_dir, "Recs_list.json"), pretty = TRUE, auto_unbox = TRUE)
write_json(Databases, file.path(output_dir, "Databases.json"), pretty = TRUE, auto_unbox = TRUE)

df_count <- as.matrix(GetAssayData(ser_obj, "data", "Spatial"))
if (!all(rownames(exprMat.Impute) %in% rownames(df_count))) stop("ALRA returned unknown genes.")
df_count <- t(df_count[rownames(exprMat.Impute), ])
exprMat.Impute <- t(as.matrix(exprMat.Impute))

write.table(df_count, file.path(output_dir, "raw_expression_mtx.csv"), sep = ",", row.names = TRUE, col.names = TRUE)
write.table(exprMat.Impute, file.path(output_dir, "imputation_expression_mtx.csv"), sep = ",", row.names = TRUE, col.names = TRUE)
write.table(sub_anno, file.path(output_dir, "cell_meta.csv"), sep = ",", row.names = FALSE, col.names = TRUE)
write.table(sub_loca, file.path(output_dir, "cell_location.csv"), sep = ",", row.names = TRUE, col.names = TRUE)
