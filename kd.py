import numpy as np
import heapq
import time
import knn

def _axis_name(axis):
     return "xyz"[axis] if axis < 3 else f"ось {axis}"

class _Node:
     __slots__ = ("idx", "axis", "left", "right")
     def __init__(self,idx,axis,left,right):
        self.idx = idx #индекс точки в массиве
        self.axis = axis #по какой оси координат делим
        self.left = left #точки с координатой <= координаты узла
        self.right = right #точки с координатой >= координаты узла

class KDTree:
     def __init__(self, X):
        self.X = np.asarray(X, dtype=float) # помещается массив
        self.n, self.dim = self.X.shape # размерность датасета (n- число точек, dim - число признаков)
        self.root = self._build(np.arange(self.n), depth=0) # корень дерева

     def _build(self, ids, depth):
        if len(ids) == 0:
             return None # если точек нет то ветвь пустая
        axis = depth%self.dim # определяет ось, они чередуются x, y, z, x, y, ...
        choords = self.X[ids, axis] #определяем координаты точек на заданной оси
        mid = len(ids) // 2 # позиция медианы
        ids = ids[np.argpartition(choords,mid)] #помещение реальной медианы на найденную
        return _Node(
             idx=int(ids[mid]),
             axis=axis,
             left=self._build(ids[:mid], depth + 1),
             right=self._build(ids[mid + 1:], depth + 1),
        ) # возвращаем вершину дерева

     def query(self, q, k=1, verbose=False):
        q = np.asarray(q, dtype=float)
        k = min(k, self.n)
        heap = []
        self._search(self.root, q, k, heap, verbose, depth=0)
        res = sorted((-d2, i) for d2, i in heap)
        dists = np.sqrt([d2 for d2, _ in res])
        idxs = np.array([i for _, i in res], dtype=int)
        return dists, idxs

     def _search(self, node, q, k, heap, verbose, depth):
        if node is None:
             return
        pad = "" * depth
        point = self.X[node.idx]
        diff_vec = q - point
        d2 = float(diff_vec @ diff_vec)
        if len(heap) < k:
             heapq.heappush(heap, (-d2, node.idx))
             action = "в куче меньше k точек -> добавляем"
        elif d2 < -heap[0][0]:
             heapq.heapreplace(heap, (-d2, node.idx))
             action = "лучше худшего кандидата -> заменяем его"
        else:
             action = "не лучше худшего кандидата -> пропускаем"
        if verbose:
             print(f"{pad}узел {point.tolist()}: расстояние² = {d2:.2f} -> {action}")
        diff = q[node.axis] - point[node.axis]    # на какой стороне плоскости запрос
        near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
        if verbose and near is not None:
             side = "левую" if diff < 0 else "правую"
             print(f"{pad}запрос {_axis_name(node.axis)}={q[node.axis]:g} "
                        f"vs узел {_axis_name(node.axis)}={point[node.axis]:g} "
                        f"-> сначала идём в {side} ветвь")
        self._search(near, q, k, heap, verbose, depth + 1)
        go_far = len(heap) < k or diff * diff < -heap[0][0]
        if verbose and far is not None:
             if len(heap) < k:
                     print(f"{pad}дальняя ветвь: кандидатов меньше k -> заглядываем")
             elif go_far:
                     print(f"{pad}дальняя ветвь: расстояние до плоскости² = {diff*diff:.2f} "
                             f"< худший² = {-heap[0][0]:.2f} -> заглядываем")
             else:
                     print(f"{pad}дальняя ветвь: расстояние до плоскости² = {diff*diff:.2f} "
                             f">= худший² = {-heap[0][0]:.2f} -> ОТСЕКАЕМ ветвь целиком")
        if go_far:
             self._search(far, q, k, heap, verbose, depth + 1)
