from TALENT.model.classical_methods.native_categorical import NativeCategoricalMethod

class ScorecardMethod(NativeCategoricalMethod):
    """Credit scorecard: a linear model on optimally binned features.

    Binary classification uses weight-of-evidence bins, logistic regression and
    points, where a higher score means a lower probability of class 1.
    Regression uses the mean target per bin and ridge regression. ``C`` is the
    inverse regularization strength of the linear model. All other options go to
    ``optbinning.BinningProcess``. After fitting, ``self.model.table()`` returns
    the scorecard.

    A feature that separates the two classes perfectly has no finite weight of
    evidence, so optbinning merges it into one bin and it does not contribute.
    """
    def construct_model(self, model_config = None):
        if self.is_multiclass:
            raise ValueError("Scorecard supports binary classification and regression only.")
        if model_config is None:
            model_config = self.args.config['model']
        try:
            from optbinning import BinningProcess, Scorecard
        except ImportError as exc:
            raise ImportError("Scorecard requires the optional backend. Install it with pip install 'optbinning>=1.1.0'.") from exc
        from sklearn.linear_model import LogisticRegression, Ridge
        options = dict(model_config)
        C = options.pop('C', 1.0)
        if self.is_regression:
            self.model = Scorecard(BinningProcess(**options), Ridge(alpha=1 / C), target_dtype='continuous')
        else:
            self.model = Scorecard(
                BinningProcess(**options), LogisticRegression(C=C, max_iter=5000), target_dtype='binary',
                scaling_method='pdo_odds', scaling_method_params={'pdo': 20, 'odds': 50, 'scorecard_points': 600},
            )
