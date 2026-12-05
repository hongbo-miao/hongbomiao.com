use std::collections::BTreeMap;

use relate::{Database, QueryResult, Value};

fn main() -> relate::Result<()> {
    // Use ":memory:" for a throwaway graph; a path persists to disk.
    let db = Database::open("data/friends")?;
    let mut conn = db.connect()?;
    conn.query("MATCH (n) DETACH DELETE n")?;

    // Create nodes and relationships.
    // `embedding` is a toy interest vector: [sports, music, coding]
    conn.query(
        "CREATE (alice:Person {name: 'Alice', age: 30, embedding: [0.9, 0.1, 0.8]}),
                (bob:Person {name: 'Bob', age: 25, embedding: [0.1, 0.9, 0.2]}),
                (carol:Person {name: 'Carol', age: 35, embedding: [0.7, 0.2, 0.9]}),
                (dave:Person {name: 'Dave', age: 40, embedding: [0.9, 0.1, 0.7]}),
                (alice)-[:KNOWS]->(bob),
                (bob)-[:KNOWS]->(carol),
                (dave)-[:KNOWS]->(alice)",
    )?;

    // Query with parameters
    let params = BTreeMap::from([("min_age".to_string(), Value::Int(28))]);
    let result = conn.query_with_params(
        "MATCH (p:Person)
        WHERE p.age >= $min_age
        RETURN p.name, p.age
        ORDER BY p.age",
        params,
    )?;
    print(&result);

    // Traverse 1 to 2 hops
    let result = conn.query(
        "MATCH (:Person {name: 'Alice'})-[:KNOWS*1..2]->(p)
        RETURN p.name AS reachable",
    )?;
    print(&result);

    // Unreachable: Dave knows Alice, but KNOWS points the other way
    let result = conn.query(
        "MATCH (alice:Person {name: 'Alice'}), (p:Person)
        WHERE p <> alice AND NOT EXISTS { (alice)-[:KNOWS*1..2]->(p) }
        RETURN p.name AS unreachable",
    )?;
    print(&result);

    // Vector search: people with interests most similar to Alice's
    let result = conn.query(
        "MATCH (alice:Person {name: 'Alice'}), (p:Person)
        WHERE p <> alice
        RETURN p.name AS similar,
            vector.similarity.cosine(alice.embedding, p.embedding) AS score
        ORDER BY score DESC",
    )?;
    print(&result);

    // Graph + vector: the most similar person Alice can actually reach
    let result = conn.query(
        "MATCH (alice:Person {name: 'Alice'})-[:KNOWS*1..2]->(p)
        RETURN p.name AS similar_and_reachable,
            vector.similarity.cosine(alice.embedding, p.embedding) AS score
        ORDER BY score DESC LIMIT 1",
    )?;
    print(&result);

    Ok(())
}

fn print(result: &QueryResult) {
    println!("{:?}", result.header.columns);
    for row in &result.rows {
        let cells: Vec<String> = row.iter().map(|v| v.to_string()).collect();
        println!("{}", cells.join(", "));
    }
}
