import json
from neo4j import GraphDatabase

class Neo4jCoach:
    def __init__(self, uri, user, password, db_name):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.db_name = db_name

    def close(self):
        self.driver.close()

    def evaluate_pose(self, input_data):
        """
        Runs the APOC Cypher query with the input features
        """

        json_string = json.dumps(input_data)
        #print(json_string)
        
        query = """
        WITH $json_input AS jsonString
        WITH apoc.convert.fromJsonMap(jsonString) AS inputJson

        CALL apoc.cypher.run('
        WITH $params AS p
        
        // Find the root Exercise
        MATCH (root:Exercise {label: p.exercise})
        
        // Determine the current Phase
        OPTIONAL MATCH (root)-[rp:HAS_PHASE]->(ph:Phase)
        WHERE apoc.cypher.runFirstColumnSingle("RETURN " + rp.expr, p) = true
        
        WITH p, ph LIMIT 1
        
        // Check errors for this Phase
        OPTIONAL MATCH (ph)-[ec:CHECK]->(e:FormError)
        WHERE apoc.cypher.runFirstColumnSingle("RETURN " + ec.expr, p) = true

        // Get corrections
        OPTIONAL MATCH (e)-[req:REQUIRES_CORRECTION]->(c:Correction)
        
        RETURN
        ph.code AS current_status,
        [x IN collect(DISTINCT {
            error: e.code,
            error_desc: e.desc,
            severity: e.severity,
            correction: c.code,
            correction_desc: c.desc,
            priority: c.priority
        }) WHERE x.error IS NOT NULL] AS corrections_needed
        ', {params: inputJson}) YIELD value
        RETURN value
        """

        with self.driver.session(database=self.db_name) as session:
            result = session.run(query, json_input=json_string)
            record = result.single()
            if record:
                return record["value"]
            return None
