RUN        := uv run dslr
CONFIG     := config/default.yaml
MODEL      := data/model.json
TRAIN_DATA := data/datasets/dataset_train.csv
TEST_DATA  := data/datasets/dataset_test.csv
PREDICTION := data/houses.csv

all: install

install:
	uv sync

describe:
	$(RUN) describe $(TRAIN_DATA)

histogram:
	$(RUN) histogram $(TRAIN_DATA)

scatter_plot:
	$(RUN) scatter_plot $(TRAIN_DATA)

pair_plot:
	$(RUN) pair_plot $(TRAIN_DATA)

train:
	$(RUN) train --config $(CONFIG)

predict:
	$(RUN) predict --config $(CONFIG) --model $(MODEL) --dataset $(TEST_DATA) --dest $(PREDICTION)

evaluate:
	$(RUN) evaluate --config $(CONFIG) --model $(MODEL)

gui:
	$(RUN) gui --config $(CONFIG)

clean:
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +

fclean: clean
	rm -f $(MODEL) $(PREDICTION)
	rm -rf .venv

re: fclean all

.PHONY: all install describe histogram scatter_plot pair_plot train predict evaluate gui clean fclean re
