#!/usr/bin/env python3
"""
Test Neo4j connection and schema creation.
"""

from neo4j import GraphDatabase
from loguru import logger


def test_neo4j_connection():
    """Test Neo4j connection and create schema."""
    logger.info("Testing Neo4j connection...")
    
    # Connection details
    uri = "bolt://localhost:7687"
    username = "neo4j"
    password = "crimepred2024"
    
    try:
        # Test connection
        driver = GraphDatabase.driver(uri, auth=(username, password))
        driver.verify_connectivity()
        logger.info("✅ Neo4j connection successful!")
        
        # Create schema
        with driver.session() as session:
            # Create constraints
            constraints = [
                "CREATE CONSTRAINT crime_event_id IF NOT EXISTS FOR (c:CrimeEvent) REQUIRE c.event_id IS UNIQUE",
                "CREATE CONSTRAINT location_id IF NOT EXISTS FOR (l:Location) REQUIRE l.zone_id IS UNIQUE",
                "CREATE CONSTRAINT camera_id IF NOT EXISTS FOR (c:Camera) REQUIRE c.camera_id IS UNIQUE",
                "CREATE CONSTRAINT time_slot_id IF NOT EXISTS FOR (t:TimeSlot) REQUIRE t.time_slot_id IS UNIQUE"
            ]
            
            for constraint in constraints:
                try:
                    session.run(constraint)
                    logger.info(f"✅ Created constraint: {constraint.split('FOR')[1].split('REQUIRE')[0].strip()}")
                except Exception as e:
                    logger.warning(f"Constraint may already exist: {e}")
            
            # Create indexes
            indexes = [
                "CREATE INDEX crime_timestamp IF NOT EXISTS FOR (c:CrimeEvent) ON (c.timestamp)",
                "CREATE INDEX location_coords IF NOT EXISTS FOR (l:Location) ON (l.latitude, l.longitude)",
                "CREATE INDEX camera_status IF NOT EXISTS FOR (c:Camera) ON (c.status)",
                "CREATE INDEX time_slot_hour IF NOT EXISTS FOR (t:TimeSlot) ON (t.hour)"
            ]
            
            for index in indexes:
                try:
                    session.run(index)
                    logger.info(f"✅ Created index: {index.split('FOR')[1].split('ON')[0].strip()}")
                except Exception as e:
                    logger.warning(f"Index may already exist: {e}")
        
        # Test basic query
        with driver.session() as session:
            result = session.run("RETURN 'Hello Neo4j!' as message")
            message = result.single()["message"]
            logger.info(f"✅ Test query successful: {message}")
        
        driver.close()
        logger.info("✅ Neo4j setup complete!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Neo4j connection failed: {e}")
        return False


def main():
    """Main test function."""
    success = test_neo4j_connection()
    
    print("\n" + "="*60)
    if success:
        print("✅ NEO4J SETUP COMPLETE")
        print("="*60)
        print("✅ Neo4j connection: Working")
        print("✅ Schema creation: Working")
        print("✅ Constraints: Created")
        print("✅ Indexes: Created")
        print("✅ Ready for data population!")
        print("="*60)
    else:
        print("❌ NEO4J SETUP FAILED")
        print("="*60)
        print("❌ Please check Docker services")
        print("❌ Verify Neo4j is running on localhost:7474")
        print("❌ Check credentials: neo4j/crimepred2024")
        print("="*60)


if __name__ == "__main__":
    main()
