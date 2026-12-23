"""Punto de entrada de los jobs de Python en Lakeflow serverless."""

import argparse
import sys


def main():
    # La tarea puede ejecutarse sin __file__ y sin el directorio del script en sys.path.
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    folder, _ = parser.parse_known_args()
    sys.path.insert(0, folder.folder)
    from config import Config, arguments, endpoint

    arguments(parser, local=False)
    # prelabel = frames -> prelabel.sql (tarea SQL, sin Python) -> tasks.
    parser.add_argument("job", choices=("frames", "tasks", "review"))
    parser.add_argument("--scenario", choices=("all", "controls", "epp", "bobinas", "cunas", "sam"))
    parser.add_argument("--epp-endpoint", type=endpoint)
    parser.add_argument("--yoloe-endpoint", type=endpoint)
    parser.add_argument("--batch-id")
    parser.add_argument("--experiment")
    parser.add_argument("--train", choices=("true", "false"), default="false")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    config = Config(args.app_name, args.catalog, args.schema)
    if args.job == "frames":
        import frames

        frames.run(config, args.scenario)
        return
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()
    if args.job == "tasks":
        import prelabel

        prelabel.run(spark, config, args.scenario, args.epp_endpoint, args.yoloe_endpoint, args.batch_id)
    else:
        import review

        review.run(spark, config, args.experiment, train=args.train == "true", epochs=args.epochs)


if __name__ == "__main__":
    main()
