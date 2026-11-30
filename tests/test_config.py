from pathlib import Path

from fraud_detection.config import PATH_SUFFIXES, find_project_root, load_config

ROOT = find_project_root()


def test_paths_section_exists():
    cfg = load_config()
    assert {"processed_dir", "models_dir", "reports_dir", "figures_dir"} <= cfg["paths"].keys()


def test_every_path_is_absolute_and_inside_the_project():
    cfg = load_config()
    for section in cfg.values():
        if not isinstance(section, dict):
            continue
        for key, value in section.items():
            if key.endswith(PATH_SUFFIXES):
                path = Path(value)
                assert path.is_absolute(), key
                assert path.is_relative_to(ROOT), key


def test_figures_go_to_reports_figures():
    cfg = load_config()
    assert Path(cfg["paths"]["figures_dir"]) == ROOT / "reports" / "figures"


def test_absolute_paths_are_kept(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(f"paths:\n  models_dir: {tmp_path.as_posix()}\n", encoding="utf-8")
    cfg = load_config(config_file)
    assert Path(cfg["paths"]["models_dir"]) == tmp_path


def test_tuning_does_not_replace_the_main_model_by_default():
    assert load_config()["paysim_model"]["allow_tuned_main_model"] is False
