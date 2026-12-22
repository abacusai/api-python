from .return_class import AbstractApiClass


class OutreachRecords(AbstractApiClass):
    """
    Everything the Outreach pages of one company show (reainternal/outreach/views.py). Ids are hashed; what a page

    Args:
        client (ApiClient): An authenticated API Client instance
        accounts (list): The companies people were found at: id, name, website, industry, size, status, onDoNotContact, lastActivityAt.
        people (list): The people found: id, accountId, name, title, score, whyFit, contact, contactLabel, status, log, sampleEmail (subject, body), timeZones (the zones their mail goes out in) and timeZoneSource (phone, location, company_address, email_domain, your_time_zone); a lead hidden on the Sales Agent's free start has masked and teaser instead of who they are.
        sequences (list): The sequences with their steps and sending settings.
        enrollments (list): Who is in which sequence, at which step, and why paused or stopped.
        activities (list): Steps (waiting, scheduled, sent, cancelled) and replies with their kind and outcome; sendsAt: when an open step goes out by itself, at the soonest.
        automations (list): The automations with their schedule, scoring and newest runs.
        automationTemplates (list): What a new automation of each template starts with.
        inbox (list): The lines of Home: results, things that wait for the user, problems.
        doNotContact (list): The Do not contact list.
        sending (dict): The sending settings, whether sending is paused, how many steps went out in the last 24 hours, and leadTimeZones (known, total): how many leads in running sequences have a time zone of their own.
        truncated (bool): Whether the company has more people or activities than one read returns.
        inbound (dict): What answers the company's inbound channels beside its automations: calls, its sales line (externalApplicationId, settingUp, failed).
        result (dict): What the call that returned these records did (counts, who was skipped), empty for a plain read.
    """

    def __init__(
        self,
        client,
        accounts=None,
        people=None,
        sequences=None,
        enrollments=None,
        activities=None,
        automations=None,
        automationTemplates=None,
        inbox=None,
        doNotContact=None,
        sending=None,
        truncated=None,
        inbound=None,
        result=None,
    ):
        super().__init__(client, None)
        self.accounts = accounts
        self.people = people
        self.sequences = sequences
        self.enrollments = enrollments
        self.activities = activities
        self.automations = automations
        self.automation_templates = automationTemplates
        self.inbox = inbox
        self.do_not_contact = doNotContact
        self.sending = sending
        self.truncated = truncated
        self.inbound = inbound
        self.result = result
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'accounts': repr(self.accounts),
            f'people': repr(self.people),
            f'sequences': repr(self.sequences),
            f'enrollments': repr(self.enrollments),
            f'activities': repr(self.activities),
            f'automations': repr(self.automations),
            f'automation_templates': repr(self.automation_templates),
            f'inbox': repr(self.inbox),
            f'do_not_contact': repr(self.do_not_contact),
            f'sending': repr(self.sending),
            f'truncated': repr(self.truncated),
            f'inbound': repr(self.inbound),
            f'result': repr(self.result),
        }
        class_name = "OutreachRecords"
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
            'accounts': self.accounts,
            'people': self.people,
            'sequences': self.sequences,
            'enrollments': self.enrollments,
            'activities': self.activities,
            'automations': self.automations,
            'automation_templates': self.automation_templates,
            'inbox': self.inbox,
            'do_not_contact': self.do_not_contact,
            'sending': self.sending,
            'truncated': self.truncated,
            'inbound': self.inbound,
            'result': self.result,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
