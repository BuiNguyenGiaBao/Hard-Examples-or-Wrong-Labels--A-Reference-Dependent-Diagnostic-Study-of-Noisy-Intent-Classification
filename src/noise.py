import numpy as np


def _exact_n(rate, n):
    return int(
        round(float(rate) * int(n))
    )


def inject_symmetric_noise(
    clean_labels,
    num_classes,
    noise_rate,
    seed,
):
    rng = np.random.default_rng(seed)

    clean = np.asarray(
        clean_labels,
        dtype=np.int64,
    )

    noisy = clean.copy()

    n_corrupt = _exact_n(
        noise_rate,
        len(clean),
    )

    idx = rng.choice(
        len(clean),
        size=n_corrupt,
        replace=False,
    )

    for i in idx:
        candidates = np.arange(num_classes)
        candidates = candidates[
            candidates != clean[i]
        ]

        noisy[i] = int(
            rng.choice(candidates)
        )

    mask = np.zeros(
        len(clean),
        dtype=bool,
    )
    mask[idx] = True

    return noisy, mask


def inject_semantic_asymmetric_noise(
    clean_labels,
    class_mapping,
    noise_rate,
    seed,
):
    rng = np.random.default_rng(seed)

    clean = np.asarray(
        clean_labels,
        dtype=np.int64,
    )

    noisy = clean.copy()

    eligible = np.asarray(
        [
            i
            for i, y in enumerate(clean)
            if int(y) in class_mapping
            and int(class_mapping[int(y)]) != int(y)
        ],
        dtype=np.int64,
    )

    n_corrupt = min(
        _exact_n(
            noise_rate,
            len(clean),
        ),
        len(eligible),
    )

    idx = rng.choice(
        eligible,
        size=n_corrupt,
        replace=False,
    )

    for i in idx:
        noisy[i] = int(
            class_mapping[
                int(clean[i])
            ]
        )

    mask = np.zeros(
        len(clean),
        dtype=bool,
    )
    mask[idx] = True

    return noisy, mask


def inject_instance_dependent_noise(
    clean_labels,
    clean_difficulty,
    class_mapping,
    noise_rate,
    seed,
    temperature=0.25,
):
    rng = np.random.default_rng(seed)

    clean = np.asarray(
        clean_labels,
        dtype=np.int64,
    )

    difficulty = np.asarray(
        clean_difficulty,
        dtype=np.float64,
    )

    if len(clean) != len(difficulty):
        raise ValueError(
            "clean_labels and clean_difficulty length mismatch."
        )

    eligible = np.asarray(
        [
            i
            for i, y in enumerate(clean)
            if int(y) in class_mapping
            and int(class_mapping[int(y)]) != int(y)
        ],
        dtype=np.int64,
    )

    n_corrupt = min(
        _exact_n(
            noise_rate,
            len(clean),
        ),
        len(eligible),
    )

    d = difficulty[eligible]

    z = (
        d - np.max(d)
    ) / max(
        float(temperature),
        1e-6,
    )

    w = np.exp(
        np.clip(
            z,
            -50,
            50,
        )
    )

    p = w / (
        w.sum() + 1e-12
    )

    idx = rng.choice(
        eligible,
        size=n_corrupt,
        replace=False,
        p=p,
    )

    noisy = clean.copy()

    for i in idx:
        noisy[i] = int(
            class_mapping[
                int(clean[i])
            ]
        )

    mask = np.zeros(
        len(clean),
        dtype=bool,
    )
    mask[idx] = True

    return noisy, mask
