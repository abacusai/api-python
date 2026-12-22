from .image_gen_model import ImageGenModel
from .return_class import AbstractApiClass


class ImageGenSettings(AbstractApiClass):
    """
    Image generation settings

    Args:
        client (ApiClient): An authenticated API Client instance
        settings (dict): The settings for each model.
        warnings (dict): The warnings for each model.
        mediaCapabilities (dict): Maps each model to its accepted media types and input slots (derived from settings).
        lockedModels (list): Model keys the caller's plan cannot use, shown locked with an upgrade (the Studio free tier).
        model (ImageGenModel): Dropdown for models available for image generation.
    """

    def __init__(self, client, settings=None, warnings=None, mediaCapabilities=None, lockedModels=None, model={}):
        super().__init__(client, None)
        self.settings = settings
        self.warnings = warnings
        self.media_capabilities = mediaCapabilities
        self.locked_models = lockedModels
        self.model = client._build_class(ImageGenModel, model)
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'settings': repr(self.settings),
            f'warnings': repr(self.warnings),
            f'media_capabilities': repr(self.media_capabilities),
            f'locked_models': repr(self.locked_models),
            f'model': repr(self.model),
        }
        class_name = "ImageGenSettings"
        repr_str = ',\n  '.join(
            [
                f'{key}={value}'
                for key, value in repr_dict.items()
                if getattr(self, key, None) is not None and key not in self.deprecated_keys
            ]
        )
        return f"{class_name}({repr_str})"

    def to_dict(self):
        """
        Get a dict representation of the parameters in this class

        Returns:
            dict: The dict value representation of the class parameters
        """
        resp = {
            'settings': self.settings,
            'warnings': self.warnings,
            'media_capabilities': self.media_capabilities,
            'locked_models': self.locked_models,
            'model': self._get_attribute_as_dict(self.model),
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
