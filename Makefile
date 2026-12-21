.PHONY: setup smoke check pilot warm task-check grpo-smoke sft dev compare-dev grpo comparison controls panel heldout
SEED ?= 41
MANIFEST ?= runs/adapters.json
M4 := results/milestone-4
M8 := results/milestone-8
M9 := results/milestone-9
M10 := results/milestone-10
M11 := results/milestone-11
PANELS := $(addprefix $(M4)/,dev test ood_count ood_style)
# Keep the original experiment guard while allowing new, isolated modules.
NEW_STUDIES := ':(exclude)src/seeing/conflict' ':(exclude)configs/conflict.toml' \
               ':(exclude)src/seeing/interventions' ':(exclude)configs/interventions.toml' \
               ':(exclude)src/seeing/scaffolds' ':(exclude)configs/scaffolds.toml' \
               ':(exclude)src/seeing/source' ':(exclude)configs/source.toml' \
               ':(exclude)configs/confirmation.toml'

setup:
	uv sync --locked

smoke:
	uv run python -m seeing.data smoke

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -q

pilot:
	uv run modal run modal_app.py::pilot

warm:
	uv run modal run modal_app.py::warm

task-check:
	uv run modal run modal_app.py::task_check

grpo-smoke:
	uv run modal run modal_app.py::train --method grpo_smoke

sft grpo:
	uv run modal run modal_app.py::train --method $@ --seed $(SEED)

comparison:
	uv run modal run modal_app.py::comparison --sft "$(SFT)" --grpo "$(GRPO)"

controls:
	uv run modal run modal_app.py::controls

panel heldout:
	uv run modal run modal_app.py::$@ --manifest "$(MANIFEST)"

.PHONY: audit-panel report-panel review verify
audit-panel:
	mkdir -p runs
	uv run python scripts/adapters.py results/milestone-2/sft results/milestone-3/grpo $(M4)/training/* --smoke results/milestone-2/grpo-smoke --out runs/verify-manifest.json
	cmp runs/verify-manifest.json $(M4)/adapters.json
	git diff --exit-code milestone-4-freeze -- configs src modal_app.py $(M4)/adapters.json $(NEW_STUDIES)
	uv run python scripts/audit.py $(PANELS) --freeze "$$(git rev-parse 'milestone-4-freeze^{commit}')"

report-panel:
	uv run python scripts/panel_report.py $(PANELS)

review:
	uv run scripts/review.py

verify: check audit-panel verify-conflict verify-interventions verify-scaffolds verify-sources verify-wordings
	uv run python scripts/audit.py results/pilot-* results/milestone-2/dev results/milestone-3/dev
	for model in base base_tile grpo grpo_tile sft; do cmp results/milestone-3/dev/$$model.jsonl $(M4)/dev/$$model.jsonl || exit 1; done
	uv run python scripts/diagnose.py
	$(MAKE) -s --no-print-directory report-panel > runs/verify-panel.md
	cmp runs/verify-panel.md $(M4)/tables.md
	$(MAKE) -s --no-print-directory review > runs/verify-review.md
	cmp runs/verify-review.md results/milestone-7/tables.md

dev:
	uv run modal run modal_app.py::dev --adapter "$(ADAPTER)"

compare-dev:
	uv run python scripts/compare_dev.py results/milestone-2/dev/base.jsonl results/milestone-2/dev/sft.jsonl

.PHONY: report
report:
	uv run report/figures.py
	latexmk -cd -pdf -halt-on-error -interaction=nonstopmode -outdir=build report/main.tex
	cp report/build/main.pdf report/seeing-or-guessing.pdf

.PHONY: conflict-smoke conflict-dev
conflict-smoke conflict-dev:
	uv run modal run conflict_app.py::conflict --split $(patsubst conflict-%,%,$@) --manifest "$(MANIFEST)"

.PHONY: verify-conflict
verify-conflict:
	mkdir -p runs
	uv run scripts/audit_edits.py
	uv run python scripts/audit_conflict.py $(M8)/smoke $(M8)/dev
	uv run python scripts/discovery.py > runs/discovery.md
	cmp runs/discovery.md $(M8)/discovery.md
	uv run python scripts/conflict_report.py > runs/conflict.md
	cmp runs/conflict.md $(M8)/tables.md

.PHONY: verify-mixtures
verify-mixtures:
	mkdir -p runs
	uv run python scripts/inspect_mixtures.py > runs/exposure.md
	cmp runs/exposure.md results/milestone-9/exposure.md

.PHONY: intervention-smoke intervention-train
intervention-smoke:
	uv run modal run intervention_app.py::intervene --smoke

intervention-train:
	uv run modal run --detach intervention_app.py::intervene --seed $(SEED) $(if $(ONLY),--only "$(ONLY)")

INTERVENTIONS ?= runs/interventions.json
.PHONY: intervention-dev
intervention-dev:
	uv run modal run assessment_app.py::assessment --manifest "$(INTERVENTIONS)" --reference "$(MANIFEST)"

.PHONY: verify-interventions
verify-interventions: verify-mixtures
	uv run python scripts/audit_training.py $(M9)/smoke --smoke
	uv run python scripts/audit_training.py $(M9)/training --out runs/verify-interventions.json
	cmp runs/verify-interventions.json $(M9)/adapters.json
	uv run python scripts/audit_interventions.py
	uv run python scripts/intervention_report.py > runs/intervention-tables.md
	cmp runs/intervention-tables.md $(M9)/tables.md

.PHONY: scaffold-smoke scaffold-dev
scaffold-smoke scaffold-dev:
	uv run modal run scaffold_app.py::scaffold --split $(patsubst scaffold-%,%,$@) --manifest "$(INTERVENTIONS)" --reference "$(MANIFEST)"

.PHONY: verify-scaffolds
verify-scaffolds:
	mkdir -p runs
	uv run python scripts/audit_scaffolds.py $(M10)/smoke
	uv run python scripts/audit_scaffolds.py $(M10)/dev
	uv run python scripts/scaffold_report.py > runs/scaffold-tables.md
	cmp runs/scaffold-tables.md $(M10)/tables.md

.PHONY: source-smoke source-train
source-smoke:
	uv run modal run source_app.py::source_train --smoke

source-train:
	uv run modal run source_app.py::source_train --seeds "$(SEED)" $(if $(ONLY),--only "$(ONLY)")

SOURCES ?= runs/sources.json
.PHONY: source-dev source-eval-smoke
source-dev source-eval-smoke:
	uv run modal run --detach source_eval_app.py::source_panel --manifest "$(SOURCES)" --split $(if $(filter source-dev,$@),dev,smoke)

.PHONY: hard-replicas
hard-replicas:
	$(MAKE) intervention-train SEED=42 ONLY=sft_hard
	$(MAKE) intervention-train SEED=43 ONLY=sft_hard

.PHONY: photo-smoke confirm
photo-smoke:
	uv run modal run confirmation_app.py::confirm --split smoke --manifest "$(SOURCES)"

SEEDS ?= 41,42,43
confirm:
	uv run modal run --detach confirmation_app.py::confirm --split "$(SPLIT)" --seeds "$(SEEDS)" $(if $(REPLICA_MANIFEST),--manifest "$(REPLICA_MANIFEST)") $(if $(RECOVER),--recover "$(RECOVER)")

.PHONY: verify-source-dev verify-sources
verify-source-dev:
	mkdir -p runs
	uv run python scripts/audit_source_training.py $(M11)/pilot --smoke
	uv run python scripts/source_manifest.py --out runs/verify-sources.json
	cmp runs/verify-sources.json $(M11)/adapters.json
	uv run python scripts/audit_source_panel.py $(M11)/smoke --split smoke
	uv run python scripts/audit_photos.py $(M11)/photo-smoke
	uv run python scripts/audit_source_panel.py $(M11)/dev
	uv run python scripts/source_report.py > runs/source-dev.md
	cmp runs/source-dev.md $(M11)/dev-tables.md

verify-sources: verify-source-dev
	uv run python scripts/confirmation_report.py > runs/confirmation.md
	cmp runs/confirmation.md $(M11)/tables.md

.PHONY: verify-wordings
verify-wordings:
	mkdir -p runs
	uv run python scripts/audit_wording.py > runs/wordings.md
	cmp runs/wordings.md results/milestone-15/tables.md
