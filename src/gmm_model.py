"""Gaussian Mixture Model utilities."""
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

def fit_gmm(features, n_components, random_state=42):
    if n_components < 1:
        raise ValueError("n_components must be at least 1.")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    model = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        n_init=5,
        random_state=random_state
    )
    model.fit(scaled)

    return model, scaler

def select_gmm_components(features, component_values=range(1, 9)):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    results = []

    for n in component_values:
        model = GaussianMixture(
            n_components=n,
            n_init=5,
            random_state=42
        )
        model.fit(scaled)
        results.append({
            "n_components": n,
            "aic": model.aic(scaled),
            "bic": model.bic(scaled)
        })

    return results
