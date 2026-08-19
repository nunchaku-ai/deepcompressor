## ADDED Requirements

### Requirement: Sequential input preservation
Low-rank SVD task parallelism SHALL preserve the current sequential layer input dependency used by diffusion PTQ.

#### Scenario: Current layer dispatch
- **WHEN** low-rank task parallelism dispatches work for a layer
- **THEN** each task uses the layer cache produced by the existing sequential activation iterator for that layer

### Requirement: Task-level low-rank parallelism
The system SHALL distribute independent low-rank branch calibration tasks within a valid layer state across worker ranks when enabled.

#### Scenario: Multiple tasks in a layer
- **WHEN** a layer contains multiple eligible low-rank tasks and multiple worker ranks are available
- **THEN** workers process disjoint low-rank tasks using full calibration data for those tasks

### Requirement: Branch cache compatibility
The system SHALL merge task-parallel low-rank results into the existing branch state dictionary format.

#### Scenario: Rank zero merge
- **WHEN** all workers complete their assigned low-rank tasks
- **THEN** rank zero writes a branch state dictionary loadable by the existing low-rank branch load path

### Requirement: Default behavior
The existing single-process low-rank calibration behavior SHALL remain unchanged unless task parallelism is explicitly enabled.

#### Scenario: Task parallelism disabled
- **WHEN** low-rank task parallelism is not enabled
- **THEN** PTQ uses the existing serial low-rank calibration path
