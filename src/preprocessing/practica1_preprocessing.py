
import pandas as pd
import numpy as np


from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder, RobustScaler
from sklearn.base import BaseEstimator, TransformerMixin
from feature_engine.encoding import RareLabelEncoder


class Practica1Preprocess(BaseEstimator, TransformerMixin):
	GRADE_ORDER        = ["A", "B", "C", "D", "E", "F", "G"]
	SUB_GRADE_ORDER    = [f"{g}{n}" for g in GRADE_ORDER for n in range(1, 6)]
	EMP_LENGTH_ORDER   = [
		"< 1 year", "1 year", "2 years", "3 years", "4 years",
		"5 years", "6 years", "7 years", "8 years", "9 years", "10+ years"
	]

	ORDINAL_COLS = ["grade", "sub_grade", "emp_length"]
	ORDINAL_CATEGORIES = [GRADE_ORDER, SUB_GRADE_ORDER, EMP_LENGTH_ORDER]

	NULL_DROP_THRESHOLD = 0.99150

	TARGET_VAR = "loan_status"

	def __init__(
		self,
		variables_path: str = "data/variables_withExperts.xlsx",
		knn_neighbors: int = 3,
		robust_scaler_quantile_range: tuple = (25.0, 75.0),
		income_bins: list = None,
		target_encoder_smooth: str = "auto",
	):
		self.variables_path = variables_path

		self.knn_neighbors = knn_neighbors
		self.robust_scaler_quantile_range = robust_scaler_quantile_range
		self.income_bins = income_bins
		self.target_encoder_smooth = target_encoder_smooth

		self.raw_predictors_vars	= None
		self.null_vars				= None

		self.numeric_vars			= None
		self.categoric_vars			= None
		self.cols_ordinal_present	= None
		self.cols_target_encode		= None
		self.reference_date       = None

		self.imputer_numeric		= None
		self.imputer_categorical	= None
		# uso encoded_value=-1 para que valores desconocidos en test no rompan
		self.ordinal_encoder		= OrdinalEncoder(
        categories=self.ORDINAL_CATEGORIES,
        handle_unknown="use_encoded_value",
        unknown_value=-1
		)
		self.target_encoder			= None
		# agrupa ocupaciones con menos del 1% de frecuencia en "Rare"
		self.rare_encoder			= RareLabelEncoder(
			tol=0.01,
			n_categories=10,
			variables=["emp_title"]
		)
		self.robust_scaler			= None
		self.income_bin_edges		= None
		self.feature_names_out		= None

	def fit(self, data_path: str):

		
		# cargo los datos de train
		df = pd.read_csv(data_path)
		x = df.drop(columns=[self.TARGET_VAR])
		y = df[self.TARGET_VAR]

		# me quedo solo con las variables marcadas como posible_predictora en el excel
		self.raw_predictors_vars = pd.read_excel(self.variables_path)
		self.raw_predictors_vars = (
			self.raw_predictors_vars
			.query("posible_predictora == 'si'")
			.variable
			.tolist()
		)

		x = x[self.raw_predictors_vars].copy()

		# elimino columnas casi vacías (>99% nulos) y zip_code que no aporta nada
		self.null_vars = (
			(x.isnull().sum() / len(x))
			.sort_values(ascending=False)
			.to_frame(name="nulls_perc")
			.reset_index()
		)

		var_with_most_nulls = self.null_vars.query(
			"nulls_perc >= @self.NULL_DROP_THRESHOLD"
		)["index"].tolist()

		x = x.drop(columns=var_with_most_nulls, errors="ignore")
		x = x.drop(columns=["zip_code"], errors="ignore")

		# Feature engineering
		# convierto earliest_cr_line a meses de antigüedad, más útil que la fecha raw
		x["earliest_cr_line"] = pd.to_datetime(
			x["earliest_cr_line"], format="%b-%Y", errors="coerce"
		)

		# guardo la fecha de referencia del train para aplicarla igual en test
		self.reference_date = x["earliest_cr_line"].max()
		if pd.isna(self.reference_date):
			self.reference_date = pd.Timestamp.today()

		x["antiguedad_cr_meses"] = (
			(self.reference_date.year - x["earliest_cr_line"].dt.year) * 12 +
			(self.reference_date.month - x["earliest_cr_line"].dt.month)
		)
		x = x.drop(columns=["earliest_cr_line"], errors="ignore")

		# combino los dos extremos del FICO en una sola variable media
		if {"fico_range_low", "fico_range_high"}.issubset(x.columns):
			x["fico_medio"] = (x["fico_range_low"] + x["fico_range_high"]) / 2
			x = x.drop(columns=["fico_range_low", "fico_range_high"], errors="ignore")

		# ratio cuota/ingreso mensual: cuánto pesa la cuota sobre lo que gana el cliente
		x["ratio_cuota_ingreso"] = x["installment"] / (
			x["annual_inc"].replace(0, np.nan) / 12
		)

		# % de crédito revolving utilizado respecto al límite
		x["ratio_revol"] = x["revol_bal"] / (x["total_rev_hi_lim"] + 1)

		# binning del ingreso en 5 tramos por percentiles (aprendo los cortes en train)
		income_clean = x["annual_inc"].dropna()
		self.income_bin_edges_ = np.percentile(
			income_clean, [0, 25, 50, 75, 90, 100]
		)
		self.income_bin_edges_ = np.unique(self.income_bin_edges_)

		x["tramo_ingreso"] = pd.cut(
			x["annual_inc"],
			bins=self.income_bin_edges_,
			labels=False,
			include_lowest=True
		)

		# normalizo emp_title a minúsculas para reducir duplicados por capitalización
		if "emp_title" in x.columns:
			x["emp_title"] = x["emp_title"].astype(str).str.lower()

		# si hay descripción del préstamo lo convierto en flag binario
		if "desc" in x.columns:
			x["tiene_descripcion"] = (
				x["desc"].notna() & (x["desc"] != "DESCONOCIDO")
			).astype(int)
			x = x.drop(columns=["desc"], errors="ignore")

		# separo numéricas y categóricas después del feature engineering
		self.numeric_vars = x.select_dtypes(include="number").columns.tolist()
		self.categoric_vars = x.select_dtypes(include="object").columns.tolist()

		self.cols_ordinal_present = [
			col for col in self.ORDINAL_COLS if col in x.columns
		]

		# el resto de categóricas van a target encoding
		self.cols_target_encode = [
			col for col in self.categoric_vars
			if col not in self.cols_ordinal_present
		]

		# imputación, todo lo aprendido solo en train
		# KNNImputer para numéricas: imputa usando los k vecinos más cercanos
		# mejor que la mediana cuando hay estructura en los datos
		self.imputer_numeric = KNNImputer(n_neighbors=self.knn_neighbors)
		self.imputer_categorical = SimpleImputer(strategy="most_frequent")

		self.imputer_numeric.fit(x[self.numeric_vars])
		if self.categoric_vars:
			self.imputer_categorical.fit(x[self.categoric_vars])

		x[self.numeric_vars] = self.imputer_numeric.transform(x[self.numeric_vars])
		if self.categoric_vars:
			x[self.categoric_vars] = self.imputer_categorical.transform(x[self.categoric_vars])

		# rare encoding antes del target encoding para no contaminar con categorías raras
		if "emp_title" in x.columns:
			self.rare_encoder.fit(x[["emp_title"]])
			x[["emp_title"]] = self.rare_encoder.transform(x[["emp_title"]])

		# ordinal encoding para grade, sub_grade y emp_length
		# tienen orden natural así que OrdinalEncoder tiene más sentido que OHE
		if self.cols_ordinal_present:
			self.ordinal_encoder.fit(x[self.cols_ordinal_present])

		# target encoding para el resto de categóricas
		# codifica cada categoría con la media del target, evita explosión de columnas
		if self.cols_target_encode:
			self.target_encoder = TargetEncoder(smooth=self.target_encoder_smooth)
			self.target_encoder.fit(x[self.cols_target_encode], y)

		# RobustScaler para numéricas: usa la mediana e IQR, es más robusto ante outliers
		# que StandardScaler, y las variables financieras tienen muchos outliers
		self.robust_scaler = RobustScaler(
			quantile_range=self.robust_scaler_quantile_range
		)
		self.robust_scaler.fit(x[self.numeric_vars])

		return self
	
	def transform(self, data_path: str):

		# Cargo los datos
		df = pd.read_csv(data_path)
		x = df.drop(columns=[self.TARGET_VAR])
		y = df[self.TARGET_VAR]

		x = x[self.raw_predictors_vars].copy()

		var_with_most_nulls = self.null_vars.query(
			"nulls_perc >= @self.NULL_DROP_THRESHOLD"
		)["index"].tolist()

		x = x.drop(columns=var_with_most_nulls, errors="ignore")
		x = x.drop(columns=["zip_code"], errors="ignore")

		# feature engineering: aplico las mismas transformaciones que en fit()
		# uso self.reference_date del train para no filtrar info del futuro
		x["earliest_cr_line"] = pd.to_datetime(
			x["earliest_cr_line"], format="%b-%Y", errors="coerce"
		)

		x["antiguedad_cr_meses"] = (
			(self.reference_date.year - x["earliest_cr_line"].dt.year) * 12 +
			(self.reference_date.month - x["earliest_cr_line"].dt.month)
		)
		x = x.drop(columns=["earliest_cr_line"], errors="ignore")

		if {"fico_range_low", "fico_range_high"}.issubset(x.columns):
			x["fico_medio"] = (x["fico_range_low"] + x["fico_range_high"]) / 2
			x = x.drop(columns=["fico_range_low", "fico_range_high"], errors="ignore")

		x["ratio_cuota_ingreso"] = x["installment"] / (
			x["annual_inc"].replace(0, np.nan) / 12
		)
		x["ratio_revol"] = x["revol_bal"] / (x["total_rev_hi_lim"] + 1)

		# uso los cortes aprendidos en train para no tener data leakage
		x["tramo_ingreso"] = pd.cut(
			x["annual_inc"],
			bins=self.income_bin_edges_,
			labels=False,
			include_lowest=True
		)

		if "emp_title" in x.columns:
			x["emp_title"] = x["emp_title"].astype(str).str.lower()

		if "desc" in x.columns:
			x["tiene_descripcion"] = (
				x["desc"].notna() & (x["desc"] != "DESCONOCIDO")
			).astype(int)
			x = x.drop(columns=["desc"], errors="ignore")

		# solo transformo las columnas que existían en train
		num_cols = [c for c in self.numeric_vars if c in x.columns]
		cat_cols = [c for c in self.categoric_vars if c in x.columns]

		x[num_cols] = self.imputer_numeric.transform(x[num_cols])
		if cat_cols:
			x[cat_cols] = self.imputer_categorical.transform(x[cat_cols])

		if "emp_title" in x.columns:
			x[["emp_title"]] = self.rare_encoder.transform(x[["emp_title"]])

		if self.cols_ordinal_present:
			cols = [c for c in self.cols_ordinal_present if c in x.columns]
			x[cols] = self.ordinal_encoder.transform(x[cols])

		if self.cols_target_encode:
			cols = [c for c in self.cols_target_encode if c in x.columns]
			x[cols] = self.target_encoder.transform(x[cols])

		x[num_cols] = self.robust_scaler.transform(x[num_cols])

		label_map = {'Fully Paid': 0, 'Charged Off': 1}
		y = y.map(label_map)

		return x, y


	def fit_transform(self, data_path: str):
		return self.fit(data_path).transform(data_path)


