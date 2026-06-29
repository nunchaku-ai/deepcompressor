## 1. Planning

- [x] 1.1 Create proposal, design, and low-rank SVD task-parallel spec

## 2. Task Extraction

- [x] 2.1 Refactor low-rank grouping logic into reusable task construction
- [x] 2.2 Add tests for task assignment and branch shard merge behavior

## 3. Task Execution

- [x] 3.1 Implement serial task executor using the extracted task representation
- [x] 3.2 Implement distributed task assignment across ranks for enabled task-parallel mode
- [x] 3.3 Merge per-rank branch state dictionaries into the existing cache format

## 4. PTQ Integration

- [x] 4.1 Add configuration flag for low-rank SVD task parallelism
- [x] 4.2 Integrate task-parallel execution into diffusion weight low-rank calibration
- [x] 4.3 Preserve the existing serial path by default

## 5. Validation

- [x] 5.1 Run unit tests for task assignment and merge behavior
- [x] 5.2 Run focused compile/import checks for edited modules
- [x] 5.3 Run OpenSpec validation for `add-lowrank-svd-task-parallel`
