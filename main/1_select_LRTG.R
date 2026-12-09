library(Seurat)
library(readr)
library(dplyr)
library(jsonlite)

rm(list = ls())
gc()

# Prefer source() metadata over an outer Rscript's --file argument.
source_files <- vapply(sys.frames(), function(frame) {
  if (is.null(frame$ofile)) "" else as.character(frame$ofile[1])
}, character(1))
source_files <- source_files[nzchar(source_files)]
file_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
script_file <- if (length(source_files)) {
  tail(source_files, 1)
} else if (length(file_arg)) {
  sub("^--file=", "", file_arg[1])
} else {
  stop("Cannot locate this script; run it with Rscript or source().")
}
script_dir <- dirname(normalizePath(script_file, winslash = "/", mustWork = TRUE))
workspace_dir <- normalizePath(file.path(script_dir, ".."), winslash = "/", mustWork = TRUE)
raw_data_dir <- file.path(script_dir, "data")
output_dir <- Sys.getenv("CCCVELO_DATA_DIR", "")
if (!nzchar(output_dir)) output_dir <- file.path("data", "processed")
output_dir <- chartr("\\", "/", path.expand(output_dir))
if (!grepl("^(/|[A-Za-z]:/)", output_dir)) output_dir <- file.path(script_dir, output_dir)
output_dir <- normalizePath(output_dir, winslash = "/", mustWork = FALSE)

database_dir <- file.path(workspace_dir, "resources", "databases")

source(file.path(workspace_dir, "resources", "R", "preprocess_code.R"))

bin60_cnt <- read.csv(file.path(raw_data_dir, "bin60_clustered_with_count.csv"))[, -1]
bin60_gene <- read_csv(file.path(raw_data_dir, "bin60_clustered_with_gene.csv"), show_col_types = FALSE)[, -1] %>% as.data.frame()
bin60_meta <- read_csv(file.path(raw_data_dir, "bin60_clustered_with_meta.csv"), show_col_types = FALSE)[, -1] %>% as.data.frame()
bin60_loc <- read_csv(file.path(raw_data_dir, "bin60_clustered_with_loc.csv"), show_col_types = FALSE)[, -1] %>% as.data.frame()

bin60_cnt <- t(bin60_cnt) %>% as.matrix()
rownames(bin60_cnt) <- toupper(bin60_gene[[1]])
colnames(bin60_cnt) <- paste0("bin60_", seq_len(ncol(bin60_cnt)))
bin60_meta$scc_anno <- gsub("/", "", bin60_meta$scc_anno)
rownames(bin60_meta) <- colnames(bin60_cnt)
rownames(bin60_loc) <- colnames(bin60_cnt)
colnames(bin60_loc) <- c("x", "y")

ser_obj <- CreateSeuratObject(
  bin60_cnt,
  meta.data = bin60_meta,
  assay = "Spatial",
  min.cells = 20
)
ser_obj@meta.data <- cbind(ser_obj@meta.data, bin60_loc[rownames(ser_obj@meta.data), ])
ser_obj$Cluster <- ser_obj$scc_anno
Idents(ser_obj) <- ser_obj$Cluster
ser_obj <- SCTransform(ser_obj, assay = "Spatial")
ser_obj <- FindVariableFeatures(ser_obj, nfeatures = 3000)

seed <- 4321  # CCCvelo v7 ALRA seed.
norm.matrix <- as.matrix(GetAssayData(ser_obj, "data", "SCT"))
exprMat.Impute <- run_Imputation(exprMat = norm.matrix, use.seed = TRUE, seed = seed)
sub_anno <- data.frame(Barcode = colnames(ser_obj), Cluster = ser_obj$Cluster)
sub_loca <- data.frame(x = ser_obj@meta.data$x, y = ser_obj@meta.data$y)
rownames(sub_loca) <- colnames(ser_obj)

Databases <- list(
  LigRecDB = read.csv(file.path(database_dir, "LigRecDB.csv"), stringsAsFactors = FALSE),
  RecTFDB = read.csv(file.path(database_dir, "RecTFDB.csv"), stringsAsFactors = FALSE),
  TFTGDB = read.csv(file.path(database_dir, "TFTGDB.csv"), stringsAsFactors = FALSE)
)
Databases$RecTFDB <- Databases$RecTFDB %>%
  .[.$score > quantile(.$score, 0.98), ] %>%
  distinct(source, target)
Databases$LigRecDB <- Databases$LigRecDB %>%
  distinct(source, target) %>%
  filter(target %in% Databases$RecTFDB$source)
Databases$TFTGDB <- Databases$TFTGDB %>%
  distinct(source, target) %>%
  filter(source %in% Databases$RecTFDB$target)

# v7 selects from the full object, including non-variable LR/TG genes.
LRTG_list <- select_LRTG(
  ser_obj, Databases,
  log.gc = 0.25, p_val_adj = 0.05, pct.ct = 0.01, expr.ct = 0.1
)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

write_json(LRTG_list[["TGs_list"]], file.path(output_dir, "TGs_list.json"), pretty = TRUE, auto_unbox = FALSE)
write_json(LRTG_list[["Ligs_expr_list"]], file.path(output_dir, "Ligs_list.json"), pretty = TRUE, auto_unbox = FALSE)
write_json(LRTG_list[["Recs_expr_list"]], file.path(output_dir, "Recs_list.json"), pretty = TRUE, auto_unbox = FALSE)
write_json(Databases, file.path(output_dir, "Databases.json"), pretty = TRUE, auto_unbox = TRUE)

# Spatial is never normalized here: its counts are the v7 raw expression data.
# Read counts explicitly so this also works when Spatial has no data layer.
df_count <- as.matrix(GetAssayData(ser_obj, slot = "counts", assay = "Spatial"))
exprMat.Impute <- as.matrix(exprMat.Impute)
if (!all(rownames(exprMat.Impute) %in% rownames(df_count))) stop("ALRA returned unknown genes.")
if (!setequal(colnames(exprMat.Impute), colnames(ser_obj))) stop("ALRA returned unexpected cells.")

# Align by gene/cell names; do not overwrite ALRA's gene names by position.
cell_ids <- colnames(ser_obj)
df_count <- t(df_count[rownames(exprMat.Impute), cell_ids, drop = FALSE])
exprMat.Impute <- t(exprMat.Impute[, cell_ids, drop = FALSE])
sub_anno <- sub_anno[match(cell_ids, sub_anno$Barcode), , drop = FALSE]
sub_loca <- sub_loca[cell_ids, c("x", "y"), drop = FALSE]

write.table(df_count, file.path(output_dir, "raw_expression_mtx.csv"), sep = ",", row.names = TRUE, col.names = NA)
write.table(exprMat.Impute, file.path(output_dir, "imputation_expression_mtx.csv"), sep = ",", row.names = TRUE, col.names = NA)
write.table(sub_anno, file.path(output_dir, "cell_meta.csv"), sep = ",", row.names = FALSE, col.names = TRUE)
# main/models/Input_prepare.py reads every coordinate column as numeric.
write.table(sub_loca, file.path(output_dir, "cell_location.csv"), sep = ",", row.names = FALSE, col.names = TRUE)
