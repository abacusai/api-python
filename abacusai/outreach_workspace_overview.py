from .return_class import AbstractApiClass


class OutreachWorkspaceOverview(AbstractApiClass):
    """
    Where an outreach workspace stands (cluster_proxy/app/public/outreach.py).

    Args:
        client (ApiClient): An authenticated API Client instance
        company (dict): The company details beside its name: website, whatYouSell.
        customers (dict): Who the company sells to: industries, regions (ids from customer_options).
        customerOptions (dict): The choices for customers: industries, regions, each a list of {id, label}.
        notes (str): What the company told us in its own words; every chat and run reads it.
        sources (list): The connected systems: type, name, group, status (ACTIVE or NEEDS_REAUTH), error, addedAt, synced, connectorService, connectedByName and connectedAccount (the teammate whose sign-in the company reads it with, and which account that is), isConnectedByMe.
        sourceCatalog (list): What can be connected: type, name, group, connectorService, synced.
        canSync (bool): Whether the workspace has something a sync can copy (a connected CRM).
        dataGaps (list): The questions on what the data is still missing after the first sync, while the user has not been through them: id, title, why, question, tools ({type, name} that can be connected). Empty otherwise.
        syncProgress (list): The steps of the newest sync: id, label, status (done, running, pending, failed).
        databaseReady (bool): Whether the workspace database is set up; null when none was asked for (a company made on the Sales Agent's free start: its first sync asks for one).
        setupStatus (str): Where a new company's setup stands (its database, its tools' sign-ins, its first sync being started): running, or failed when it stopped part way. Not set once it is done.
        syncing (bool): Whether a sync is running now.
        lastRun (dict): The newest sync run: status, error, startedAt, finishedAt, promotedAt, rowCounts.
        liveRun (dict): The sync run whose data is live.
    """

    def __init__(
        self,
        client,
        company=None,
        customers=None,
        customerOptions=None,
        notes=None,
        sources=None,
        sourceCatalog=None,
        canSync=None,
        dataGaps=None,
        syncProgress=None,
        databaseReady=None,
        setupStatus=None,
        syncing=None,
        lastRun=None,
        liveRun=None,
    ):
        super().__init__(client, None)
        self.company = company
        self.customers = customers
        self.customer_options = customerOptions
        self.notes = notes
        self.sources = sources
        self.source_catalog = sourceCatalog
        self.can_sync = canSync
        self.data_gaps = dataGaps
        self.sync_progress = syncProgress
        self.database_ready = databaseReady
        self.setup_status = setupStatus
        self.syncing = syncing
        self.last_run = lastRun
        self.live_run = liveRun
        self.deprecated_keys = {}

    def __repr__(self):
        repr_dict = {
            f'company': repr(self.company),
            f'customers': repr(self.customers),
            f'customer_options': repr(self.customer_options),
            f'notes': repr(self.notes),
            f'sources': repr(self.sources),
            f'source_catalog': repr(self.source_catalog),
            f'can_sync': repr(self.can_sync),
            f'data_gaps': repr(self.data_gaps),
            f'sync_progress': repr(self.sync_progress),
            f'database_ready': repr(self.database_ready),
            f'setup_status': repr(self.setup_status),
            f'syncing': repr(self.syncing),
            f'last_run': repr(self.last_run),
            f'live_run': repr(self.live_run),
        }
        class_name = "OutreachWorkspaceOverview"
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
            'company': self.company,
            'customers': self.customers,
            'customer_options': self.customer_options,
            'notes': self.notes,
            'sources': self.sources,
            'source_catalog': self.source_catalog,
            'can_sync': self.can_sync,
            'data_gaps': self.data_gaps,
            'sync_progress': self.sync_progress,
            'database_ready': self.database_ready,
            'setup_status': self.setup_status,
            'syncing': self.syncing,
            'last_run': self.last_run,
            'live_run': self.live_run,
        }
        return {key: value for key, value in resp.items() if value is not None and key not in self.deprecated_keys}
