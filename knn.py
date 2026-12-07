from random import seed

import numpy as np
from kd import KDTree
class KNN:
  def __init__(self, k=3, use_tree=True):
      self.k = k # количество учитываемых соседей
      self.X_train = np.array([],dtype=float)
      self.Y_train = np.array([],dtype=int)

  def train(self, X, Y):
      self.X_train = np.asarray(X, dtype=float) # помещается массив формы (n, d) где n точек d признаков
      self.Y_train = np.asarray(Y) # помещается массив формы (n1,n2, n3, n4, ... nn-1,nn) где хранятся метки классов
      return self


  def _distances(self, x):
      return np.sqrt(((self.X_train-x)**2).sum(axis=1)) #реализация алгоритма Евклидова расстояния для точек из массива X и текущей точкой x

  def _predict_one(self,x):
      distances = self._distances(x) #дистанции от x до каждой точки из массива X
      nearest = np.argsort(distances)[:self.k] # получаем индексы k самых близких точек
      labels = self.Y_train[nearest] # получаем метки близких точек
      values, counts = np.unique(labels, return_counts=True)
      return values[np.argmax(counts)] # самая частая метка

  def predict(self, X):
      X = np.asarray(X, dtype=float)
      return np.array([self._predict_one(x) for x in X])

  def score(self, X, Y):
      return float(np.mean(self.predict(X) == np.asarray(Y)))
