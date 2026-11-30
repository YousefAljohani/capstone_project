from matplotlib.figure import Figure

from fraud_detection.plots import figure_name, save_figure


def test_save_figure_writes_png_in_figures_dir(tmp_path):
    cfg = {"paths": {"figures_dir": str(tmp_path / "figures")}}
    fig = Figure()
    fig.add_subplot().plot([0, 1], [0, 1])

    path = save_figure(fig, "example", cfg)

    assert path == tmp_path / "figures" / "example.png"
    assert path.exists()
    assert path.stat().st_size < 1_000_000  # under the pre-commit large-file limit


def test_figure_name_adds_the_notebook_prefix():
    assert figure_name("ps_main_model_choice", "03c") == "03c-ps-main-model-choice"
    assert figure_name("cc_V14_by_class", "01") == "01-cc-v14-by-class"
    assert figure_name("example") == "example"
