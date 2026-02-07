def aggregate_videos(video_probs, video_labels, threshold=0.5):
    """
    Aggregates frame probabilities into video predictions.

    Returns:
        y_true: list of true video labels
        y_pred: list of predicted video labels
    """
    y_true = []
    y_pred = []

    for video_id in video_probs:
        probs = video_probs[video_id]
        mean_prob = sum(probs) / len(probs)

        pred = 1 if mean_prob >= threshold else 0

        y_pred.append(pred)
        y_true.append(video_labels[video_id])

    return y_true, y_pred
