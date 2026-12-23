import json

from fakenews.cli import main


def test_train_then_predict(headlines, tmp_path, capsys):
    folder = tmp_path / "data" / "fakenewsnet"
    folder.mkdir(parents=True)
    for (source, label), part in headlines.groupby(["source", "label"]):
        part.rename(columns={"publisher": "news_url"}).to_csv(
            folder / f"{source}_{'fake' if label else 'real'}.csv", index=False
        )
    common = ["--data", str(tmp_path / "data"), "--models", str(tmp_path / "models")]
    main([*common, "train"])
    capsys.readouterr()
    main([*common, "predict", "shocking secret after talks in the city"])
    assert json.loads(capsys.readouterr().out)["label"] == "likely_fake"
