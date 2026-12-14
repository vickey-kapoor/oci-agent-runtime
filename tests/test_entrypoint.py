from a1agent.entrypoint import prepare_data_dir


def test_prepare_data_dir_creates_workspaces(tmp_path):
    data = tmp_path / "data"
    prepare_data_dir(data)
    assert (data / "workspaces").is_dir()
