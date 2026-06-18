-- Central property registry schema — Azure SQL (SQL Server / T-SQL).
-- Apply with sqlcmd or via the Azure portal query editor:
--   sqlcmd -S <server>.database.windows.net -d <db> -G -i schema.sql
-- (-G = Microsoft Entra auth)

-- Stores every entry from every .properties / .vmargs file, normalized by
-- app -> service -> category. The registry API (registry.py) is the only writer;
-- the RAG container indexes the same files independently. Both are stamped with
-- the same release_version (git SHA) so drift is detectable.
IF OBJECT_ID(N'dbo.property_registry', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.property_registry (
        id              BIGINT IDENTITY(1,1) PRIMARY KEY,
        app             NVARCHAR(128)  NOT NULL,
        service         NVARCHAR(128)  NOT NULL,   -- first dotted segment, or 'common'
        category        NVARCHAR(64)   NOT NULL,   -- host | port | memory | vmarg | common | <stem>
        prop_key        NVARCHAR(255)  NOT NULL,   -- key with the service prefix removed
        value           NVARCHAR(1024) NOT NULL,
        release_version NVARCHAR(64)   NOT NULL,   -- git SHA / build id of the source
        updated_at      DATETIME2(0)   NOT NULL DEFAULT SYSUTCDATETIME(),
        CONSTRAINT uq_app_service_cat_key UNIQUE (app, service, category, prop_key)
    );

    -- Common read paths: by app, and by app+service.
    CREATE INDEX ix_app_service ON dbo.property_registry (app, service);
END;
GO
