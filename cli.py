import knn
import numpy as np
import csv
import time
import argparse
from functools import wraps
def read_dataset(dataset: str):
    X = []
    Y = []
    with open(dataset, "r",newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader,None)

        for row in reader:
            if not row:
                continue
            x_v = float(row[0])
            y_v = float(row[1])
            p_v = int(row[2])

            X.append([x_v,y_v])
            Y.append(p_v)
    return X,Y

def create_flags():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="путь до датасета"
    )
    parser.add_argument(
        "--k",
        type=int,
        required=False,
        default=3,
        help="параметр k, (по стандарту 3)"
    )
    parser.add_argument(
        "--object",
        nargs=2,
        required=True,
        help="параметры классифицируемого объекта"
    )
    return parser.parse_args()

def measure_time(label: str, *, return_ms: bool = False):
    """Замеряет время выполнения функции в миллисекундах и печатает его."""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            print(f"{label}: {elapsed_ms:.2f} мс")
            if return_ms:
                return result, elapsed_ms
            return result

        return wrapper

    return decorator

@measure_time("обучение по брутфорсу")
def train_bf(args,X,Y):
    return knn.KNN(k=args.k,use_tree=False).train(X, Y)
@measure_time("обучение по kd")
def train_kd(args,X,Y):
    return knn.KNN(k=args.k,use_tree=True).train(X, Y)
@measure_time("поиск дистанции брутфорсом")
def dist_bf(model,q):
    dist = model._distances(q)
    return dist, np.argsort(dist)
@measure_time("поиск дистанции деревом")
def dist_kd(model,q):
    dist = model._distances(q)
    return dist, np.argsort(dist)


def main():
    args = create_flags()
    X,Y = read_dataset(args.dataset);
    model_bf = train_bf(args,X,Y)
    model_kd = train_kd(args,X,Y)


    x,y = args.object
    q = np.array([float(x),float(y)]) #точка для которой будем определлять класс

    distances_bf,order_bf = dist_bf(model_bf,q)
    distances_kd,order_kd = dist_kd(model_kd,q)
    print("ближайшие k точек, поиск bruteforce")
    print("точка    класс   расстояние")
    for i in order_bf:
        if i in order_bf[: model_bf.k]:
            print(f"{X[i]} | {Y[i]} | {distances_bf[i]:.2f}")
    time_predict_before = time.perf_counter()
    print("\nПредсказанный класс по брутфорсу:", model_bf.predict([q])[0])
    time_predict_after = time.perf_counter()
    print("время предсказания по брутфорсу: ",(time_predict_after-time_predict_before)*1000,"мс")

    print("\n")

    print("ближайшие k точек, поиск kd-дерево")
    print("точка    класс   расстояние")
    for i in order_kd:
        if i in order_kd[: model_kd.k]:
            print(f"{X[i]} | {Y[i]} | {distances_kd[i]:.2f}")
    time_predict_before = time.perf_counter()
    print("\nПредсказанный класс по брутфорсу:", model_kd.predict([q])[0])
    time_predict_after = time.perf_counter()
    print("время предсказания по брутфорсу: ",(time_predict_after-time_predict_before)*1000,"мс")


if __name__ == "__main__":
    main()
