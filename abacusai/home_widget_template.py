from .return_class import AbstractApiClass


class HomeWidgetTemplate(AbstractApiClass):
    """
    A Home Screen widget template of the apps' gallery (reainternal/chat_llm/home_widget_templates.py)

    Args:
        client (ApiClient): An authenticated API Client instance
        id (str): The template's id, a stable slug (credits_runs).
        name (str): Its name, in the app's language when it sent one the server translates, else English.
        description (str): One line on what it shows, same language.
        setupHint (str): What the user sets up ("Connect GitHub"), same language.
        layouts (dict): A sample layout per family, {small, medium}: format v1 (HomeWidget.layout) with realistic sample data, ready to draw as the preview. Keys verbatim.
        prompt (str): The message the app sends to Chat when the user taps "Use template"; the app sends the template's id (widgetTemplateId) with it, which makes Chat build this design.
    """

    def __init__(self, client, id=None, name=None, description=None, setupHint=None, layouts=None, prompt=None):
        super().__init__(client, None)
        self.id = id
        self.name = name
        self.description = description
        self.setup_hint = setupHint
        self.layouts = layouts
        self.prompt = prompt
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'id': repr(self.id),
            f'name': repr(self.name),
            f'description': repr(self.description),
            f'setup_hint': repr(self.setup_hint),
            f'layouts': repr(self.layouts),
            f'prompt': repr(self.prompt),
        }
        class_name = "HomeWidgetTemplate"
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
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'setup_hint': self.setup_hint,
            'layouts': self.layouts,
            'prompt': self.prompt,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
