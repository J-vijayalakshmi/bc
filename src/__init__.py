"""
Breast Cancer Detection - Hybrid EfficientNet + Vision Transformer System
src package
"""

__version__ = "1.0.0"
__author__ = "AI Medical Imaging Team"

from .preprocess import (
    preprocess_image,
    apply_clahe,
    normalize_image,
    load_and_preprocess_batch,
    stratified_train_test_split,
    get_augmentation_generator
)

from .efficientnet_branch import (
    build_efficientnet_branch,
    get_efficientnet_config
)

from .vit_branch import (
    build_vit_branch,
    get_vit_config
)

from .hybrid_model import (
    build_hybrid_model,
    compile_hybrid_model,
    get_hybrid_model_config,
    print_model_summary
)

from .train import (
    train_hybrid_model,
    evaluate_model,
    create_callbacks,
    print_training_summary
)

from .evaluate import (
    generate_confusion_matrix_plot,
    generate_roc_curve,
    generate_precision_recall_curve,
    plot_training_history,
    create_evaluation_report
)

from .gradcam import (
    GradCAM,
    generate_efficientnet_gradcam,
    overlay_gradcam_on_image,
    create_gradcam_visualization,
    get_gradcam_analysis
)

from .utils import (
    load_hybrid_model,
    predict_malignancy,
    get_risk_level,
    get_model_info,
    get_dataset_statistics,
    create_prediction_report
)

__all__ = [
    'preprocess_image',
    'apply_clahe',
    'normalize_image',
    'load_and_preprocess_batch',
    'stratified_train_test_split',
    'get_augmentation_generator',
    'build_efficientnet_branch',
    'get_efficientnet_config',
    'build_vit_branch',
    'get_vit_config',
    'build_hybrid_model',
    'compile_hybrid_model',
    'get_hybrid_model_config',
    'print_model_summary',
    'train_hybrid_model',
    'evaluate_model',
    'create_callbacks',
    'print_training_summary',
    'generate_confusion_matrix_plot',
    'generate_roc_curve',
    'generate_precision_recall_curve',
    'plot_training_history',
    'create_evaluation_report',
    'GradCAM',
    'generate_efficientnet_gradcam',
    'overlay_gradcam_on_image',
    'create_gradcam_visualization',
    'get_gradcam_analysis',
    'load_hybrid_model',
    'predict_malignancy',
    'get_risk_level',
    'get_model_info',
    'get_dataset_statistics',
    'create_prediction_report'
]
