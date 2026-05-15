
import pandas as pd
from functools import partial
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_classif


class Practica1Filtering:

    def __init__(
        self,
        variance_threshold=0.01,
        k_best=20,
        random_state=42,
    ):
        self.variance_threshold = variance_threshold
        self.k_best = k_best
        self.random_state = random_state

        self._variance_selector = None
        self._kbest_selector = None

        self._features_after_variance = []
        self._features_selected = []
        self._n_features_input = None


    def fit(self, X, y):

        self._n_features_input = X.shape[1]

        # Filtro 1: elimino features con varianza muy baja, casi constantes
        # con threshold=0.01 elimino columnas que apenas cambian entre observaciones
        self._variance_selector = VarianceThreshold(threshold=self.variance_threshold)
        self._variance_selector.fit(X)

        mask_var = self._variance_selector.get_support()
        X_var = X.loc[:, mask_var]
        self._features_after_variance = X_var.columns.tolist()

        # por si k_best > features disponibles tras el filtro anterior
        k = min(self.k_best, X_var.shape[1])

        # uso mutual_info_classif porque mide dependencia no lineal con el target,
        # más general que f_classif que asume relación lineal
        # fijo random_state para que los resultados sean reproducibles
        score_func = partial(
            mutual_info_classif,
            random_state=self.random_state
        )

        # Filtro 2: me quedo con las k features con más información mutua con el target
        self._kbest_selector = SelectKBest(
            score_func=score_func,
            k=k,
        )
        self._kbest_selector.fit(X_var, y)

        mask_kb = self._kbest_selector.get_support()
        self._features_selected = [
            col for col, keep in zip(X_var.columns, mask_kb) if keep
        ]

        return self

    def transform(self, X):
        
        # aplico la selección aprendida en fit(), mismas columnas en train y test
        return X[self._features_selected].copy()

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
    
    def print_summary(self):
        n_after_var = len(self._features_after_variance)
        n_after_kb  = len(self._features_selected)

        print("=" * 60)
        print("RESUMEN DEL PIPELINE DE FILTRADO")
        print("=" * 60)
        print(f"  Features iniciales:             {self._n_features_input}")
        print(f"  Eliminadas por varianza:        -{self._n_features_input - n_after_var}")
        print(f"  Eliminadas por SelectKBest:     -{n_after_var - n_after_kb}")
        print(f"  Features seleccionadas finales: {n_after_kb}")
        print("=" * 60)
