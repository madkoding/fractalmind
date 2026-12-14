use super::connection::DatabaseConnection;
use anyhow::{Context, Result};
use tracing::info;

/// Inicializa el esquema de la base de datos
pub async fn initialize_schema(db: &DatabaseConnection) -> Result<()> {
    info!("Initializing database schema...");

    // Definir tabla de nodos fractales
    define_nodes_table(db).await?;

    // Definir tabla de aristas
    define_edges_table(db).await?;

    // Definir índices HNSW para búsqueda vectorial
    define_vector_indexes(db).await?;

    // Definir namespaces y scopes
    define_namespaces(db).await?;

    // Definir tablas para modelos fractales
    define_fractal_models_tables(db).await?;

    // Definir tabla de configuración del sistema
    define_system_config_table(db).await?;

    info!("Database schema initialized successfully");

    Ok(())
}

/// Define la tabla de nodos fractales
async fn define_nodes_table(db: &DatabaseConnection) -> Result<()> {
    // Use SCHEMALESS to allow flexible object fields for embedding and metadata
    let query = r#"
        DEFINE TABLE IF NOT EXISTS nodes SCHEMALESS;

        DEFINE INDEX IF NOT EXISTS idx_uuid ON TABLE nodes COLUMNS uuid UNIQUE;
        DEFINE INDEX IF NOT EXISTS idx_namespace ON TABLE nodes COLUMNS namespace;
        DEFINE INDEX IF NOT EXISTS idx_status ON TABLE nodes COLUMNS status;
        DEFINE INDEX IF NOT EXISTS idx_node_type ON TABLE nodes COLUMNS node_type;
        DEFINE INDEX IF NOT EXISTS idx_depth_level ON TABLE nodes COLUMNS depth_level;
    "#;

    db.query(query)
        .await
        .context("Failed to define nodes table")?;

    info!("Nodes table defined");
    Ok(())
}

/// Define la tabla de aristas
async fn define_edges_table(db: &DatabaseConnection) -> Result<()> {
    // Use SCHEMALESS to allow flexible serialization from Rust types
    // SurrealDB SCHEMAFULL requires native datetime types which are complex
    // to serialize correctly from chrono::DateTime
    let query = r#"
        DEFINE TABLE IF NOT EXISTS edges SCHEMALESS;

        DEFINE INDEX IF NOT EXISTS idx_from ON TABLE edges COLUMNS from;
        DEFINE INDEX IF NOT EXISTS idx_to ON TABLE edges COLUMNS to;
        DEFINE INDEX IF NOT EXISTS idx_edge_type ON TABLE edges COLUMNS edge_type;
    "#;

    db.query(query)
        .await
        .context("Failed to define edges table")?;

    info!("Edges table defined");
    Ok(())
}

/// Define índices HNSW para búsqueda vectorial eficiente
async fn define_vector_indexes(db: &DatabaseConnection) -> Result<()> {
    // SurrealDB 3.x+ ya no tiene índices MTREE; se usa HNSW con los mismos
    // parámetros. Usar solo el índice principal para Nomic (768 dims) por ahora
    // Los demás modelos pueden agregarse cuando se usen
    let query = r#"
        DEFINE INDEX IF NOT EXISTS idx_embedding_vector ON TABLE nodes
            FIELDS embedding.vector
            HNSW DIMENSION 768
            DIST COSINE
            TYPE F32;
    "#;

    db.query(query)
        .await
        .context("Failed to define vector indexes")?;

    info!("Vector indexes (HNSW) defined");
    Ok(())
}

/// Define namespaces y scopes para multi-usuario
async fn define_namespaces(db: &DatabaseConnection) -> Result<()> {
    let query = r#"
        DEFINE TABLE IF NOT EXISTS namespaces SCHEMAFULL;
        DEFINE FIELD IF NOT EXISTS name ON TABLE namespaces TYPE string;
        DEFINE FIELD IF NOT EXISTS namespace_type ON TABLE namespaces TYPE string;
        DEFINE FIELD IF NOT EXISTS description ON TABLE namespaces TYPE string;
        DEFINE FIELD IF NOT EXISTS created_at ON TABLE namespaces TYPE datetime;

        DEFINE INDEX IF NOT EXISTS idx_namespace_name ON TABLE namespaces COLUMNS name UNIQUE;

        DEFINE TABLE IF NOT EXISTS scopes SCHEMAFULL;
        DEFINE FIELD IF NOT EXISTS user_id ON TABLE scopes TYPE string;
        DEFINE FIELD IF NOT EXISTS namespace ON TABLE scopes TYPE string;
        DEFINE FIELD IF NOT EXISTS permissions ON TABLE scopes TYPE object;
        DEFINE FIELD IF NOT EXISTS created_at ON TABLE scopes TYPE datetime;
        DEFINE FIELD IF NOT EXISTS expires_at ON TABLE scopes TYPE option<datetime>;

        DEFINE INDEX IF NOT EXISTS idx_scope_user ON TABLE scopes COLUMNS user_id;
    "#;

    db.query(query)
        .await
        .context("Failed to define namespaces")?;

    info!("Namespaces and scopes defined");
    Ok(())
}

/// Define tablas para modelos fractales
async fn define_fractal_models_tables(db: &DatabaseConnection) -> Result<()> {
    let query = r#"
        DEFINE TABLE IF NOT EXISTS fractal_models SCHEMALESS;

        DEFINE INDEX IF NOT EXISTS idx_fractal_models_name ON TABLE fractal_models COLUMNS name;
        DEFINE INDEX IF NOT EXISTS idx_fractal_models_status ON TABLE fractal_models COLUMNS status;

        DEFINE TABLE IF NOT EXISTS fractal_model_nodes SCHEMALESS;

        DEFINE INDEX IF NOT EXISTS idx_fractal_nodes_model ON TABLE fractal_model_nodes COLUMNS model_id;
        DEFINE INDEX IF NOT EXISTS idx_fractal_nodes_level ON TABLE fractal_model_nodes COLUMNS level;
        
        DEFINE TABLE IF NOT EXISTS upload_sessions SCHEMALESS;

        DEFINE INDEX IF NOT EXISTS idx_upload_sessions_id ON TABLE upload_sessions COLUMNS upload_id UNIQUE;
        DEFINE INDEX IF NOT EXISTS idx_upload_sessions_status ON TABLE upload_sessions COLUMNS status;
    "#;

    db.query(query)
        .await
        .context("Failed to define fractal models tables")?;

    info!("Fractal models tables defined");
    Ok(())
}

/// Inicializa el esquema de modelos fractales
#[allow(dead_code)]
pub async fn initialize_fractal_models_schema(db: &DatabaseConnection) -> Result<()> {
    info!("Initializing fractal models schema...");
    define_fractal_models_tables(db).await?;
    info!("Fractal models schema initialized successfully");
    Ok(())
}

/// Inserta el namespace global por defecto
pub async fn seed_global_namespace(db: &DatabaseConnection) -> Result<()> {
    let query = r#"
        CREATE namespaces:global SET
            name = "global_knowledge",
            namespace_type = "global",
            description = "Shared global knowledge base",
            created_at = time::now();
    "#;

    db.query(query)
        .await
        .context("Failed to seed global namespace")?;

    info!("Global namespace seeded");
    Ok(())
}

/// Define tabla de configuración del sistema (LLM, etc.)
async fn define_system_config_table(db: &DatabaseConnection) -> Result<()> {
    let query = r#"
        DEFINE TABLE IF NOT EXISTS system_config SCHEMAFULL;
        DEFINE FIELD IF NOT EXISTS key ON TABLE system_config TYPE string;
        DEFINE FIELD IF NOT EXISTS value ON TABLE system_config TYPE object;
        DEFINE FIELD IF NOT EXISTS updated_at ON TABLE system_config TYPE datetime;
        DEFINE INDEX IF NOT EXISTS idx_key ON TABLE system_config COLUMNS key UNIQUE;
    "#;

    db.query(query)
        .await
        .context("Failed to define system_config table")?;

    info!("System config table defined");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Note: Estos tests requieren una instancia de SurrealDB corriendo
    // En un entorno de CI/CD, usar un contenedor temporal

    #[tokio::test]
    #[ignore] // Ignorar por defecto, ejecutar con: cargo test -- --ignored
    async fn test_initialize_schema() {
        dotenv::dotenv().ok();
        let config = crate::db::connection::DbConfig::from_env().unwrap();
        let db = crate::db::connection::connect_db(&config).await.unwrap();

        let result = initialize_schema(&db).await;
        assert!(result.is_ok());
    }
}
