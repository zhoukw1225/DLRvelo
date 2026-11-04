library(Seurat)
library(Matrix)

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

input_h5ad <- Sys.getenv(
  "CCCVELO_EMBRYO_H5AD",
  file.path(script_dir, "data", "E8.5_rep1_201104_12.h5ad")
)
output_rds <- Sys.getenv(
  "CCCVELO_EMBRYO_RDS",
  file.path(script_dir, "data", "E8.5_rep1_201104_12_precessed.rds")
)
python_bin <- Sys.getenv("CCCVELO_PYTHON", Sys.which("python"))

if (!file.exists(input_h5ad)) stop("Embryo H5AD not found: ", input_h5ad)
if (!file.exists(python_bin)) stop("CCCvelo Python not found: ", python_bin)
Sys.setenv(
  PYTHONUTF8 = "1",
  PYTHONIOENCODING = "utf-8",
  RETICULATE_PYTHON = python_bin
)
library(reticulate)
if (!py_module_available("h5py")) {
  stop("Python package 'h5py' is unavailable. Set CCCVELO_PYTHON to the CCCvelo Python executable.")
}

h5py <- import("h5py", convert = FALSE)
h5 <- h5py$File(input_h5ad, "r")
read_array <- function(path) py_to_r(py_get_item(h5, path)$`__array__`())
read_text <- function(path) py_to_r(py_get_item(h5, path)$asstr()$`__array__`())
read_csr <- function(path) {
  indptr <- as.integer(read_array(file.path(path, "indptr")))
  shape <- as.integer(py_to_r(py_get_item(h5, path)$attrs$get("shape")))
  sparseMatrix(
    i = rep.int(seq_len(shape[1]), diff(indptr)),
    j = as.integer(read_array(file.path(path, "indices"))) + 1L,
    x = as.numeric(read_array(file.path(path, "data"))),
    dims = shape
  )
}

cells <- as.character(read_text("obs/_index"))
genes <- toupper(as.character(read_text("var/gene_symbols")))
cell_state_codes <- as.integer(read_array("obs/cell_state/codes"))
cell_state_levels <- as.character(read_text("obs/cell_state/categories"))
counts <- as(t(read_csr("raw/X")), "CsparseMatrix")
normalized <- as(t(read_csr("X")), "CsparseMatrix")
coordinates <- read_array("obsm/spatial")
h5$close()

if (any(cell_state_codes < 0L)) stop("H5AD contains missing cell_state annotations.")
metadata <- data.frame(
  cell_state = cell_state_levels[cell_state_codes + 1L],
  row.names = cells,
  check.names = FALSE
)

if (anyDuplicated(genes)) {
  unique_genes <- unique(genes)
  collapse <- sparseMatrix(
    i = match(genes, unique_genes),
    j = seq_along(genes),
    x = 1,
    dims = c(length(unique_genes), length(genes))
  )
  counts <- collapse %*% counts
  normalized <- collapse %*% normalized
  message("Collapsed ", length(genes) - length(unique_genes), " duplicate gene row(s) after uppercasing.")
  genes <- unique_genes
}

stopifnot(
  length(genes) == nrow(counts),
  length(cells) == ncol(counts),
  identical(dim(counts), dim(normalized)),
  !anyDuplicated(genes),
  "cell_state" %in% colnames(metadata),
  nrow(coordinates) == length(cells),
  ncol(coordinates) == 2
)

dimnames(counts) <- list(genes, cells)
dimnames(normalized) <- list(genes, cells)

ser_obj <- CreateSeuratObject(
  counts = counts,
  assay = "Spatial",
  meta.data = metadata
)
ser_obj <- SetAssayData(
  ser_obj,
  assay = "Spatial",
  slot = "data",
  new.data = normalized
)
ser_obj$x <- coordinates[, 1]
ser_obj$y <- coordinates[, 2]

dir.create(dirname(output_rds), recursive = TRUE, showWarnings = FALSE)
saveRDS(ser_obj, output_rds)
message("Saved embryo Seurat object: ", output_rds)
