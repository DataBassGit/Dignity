import os
import sqlite3
from typing import Tuple, List, Dict
from agentforge.config import Config
from agentforge.storage.chroma_storage import ChromaStorage
from agentforge.storage.chroma_recover import recover_collection


def check_collection_health(client, db_path: str, collection_name: str) -> Tuple[bool, str, int, int]:
    """
    Scans a collection without modifying data.

    Returns:
        Tuple[is_broken (bool), status_reason (str), sqlite_count (int), client_count (int)]
    """
    sqlite_path = os.path.join(db_path, "chroma.sqlite3")
    sqlite_count = 0
    client_count = -1
    col_uuid = None

    # 1. Query raw records across ALL segments in SQLite
    try:
        conn = sqlite3.connect(sqlite_path)
        cursor = conn.cursor()

        cursor.execute("SELECT id FROM collections WHERE name = ?", (collection_name,))
        col_row = cursor.fetchone()

        if col_row:
            col_uuid = col_row[0]
            cursor.execute('''
                SELECT COUNT(DISTINCT e.id) 
                FROM embeddings e 
                JOIN segments s ON e.segment_id = s.id 
                WHERE s.collection = ?
            ''', (col_uuid,))

            count_row = cursor.fetchone()
            if count_row:
                sqlite_count = count_row[0]

        conn.close()
    except sqlite3.Error as e:
        return True, f"SQLite Read Error ({e})", 0, -1

    # 2. Query active count from the Chroma client
    try:
        col = client.get_collection(name=collection_name)
        client_count = col.count()
    except Exception as e:
        return True, "Index Corruption / Unreachable", sqlite_count, -1

    # 3. Mismatch Check
    if sqlite_count != client_count:
        return True, "Sync Mismatch", sqlite_count, client_count

    # 4. Zero-Record Check: Check if metadata exists even if vector count is 0
    if sqlite_count == 0 or client_count == 0:
        orphan_metadata_found = False
        if col_uuid:
            try:
                conn = sqlite3.connect(sqlite_path)
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM segments WHERE collection = ?", (col_uuid,))
                segment_ids = [r[0] for r in cursor.fetchall()]

                if segment_ids:
                    placeholders = ",".join(["?"] * len(segment_ids))
                    cursor.execute(
                        f"SELECT COUNT(*) FROM embedding_metadata WHERE id IN "
                        f"(SELECT id FROM embeddings WHERE segment_id IN ({placeholders}))",
                        segment_ids
                    )
                    meta_count = cursor.fetchone()[0]
                    if meta_count > 0:
                        orphan_metadata_found = True
                conn.close()
            except sqlite3.Error:
                pass

        if orphan_metadata_found:
            return True, "Orphaned Metadata (Recoverable)", sqlite_count, client_count
        else:
            return True, "Zero Entries (Empty Table)", sqlite_count, client_count

    return False, "Healthy", sqlite_count, client_count


def recover_agentforge_database(storage_id: str = "default"):
    """
    Performs a full diagnostic precheck across all ChromaDB collections,
    reports broken tables, and requests user confirmation before executing recovery.
    """
    print("[*] Initializing AgentForge ChromaStorage instance...")
    storage = ChromaStorage.get_or_create(storage_id=storage_id)

    client = storage.client
    embedding_func = storage.embedding
    configured_db_path = storage.db_path

    # Path Resolution
    db_path = configured_db_path
    config = Config()
    persist_setting = config.settings.storage["options"].get("persist_directory", "db")
    base_persist_path = str(config.project_root / persist_setting)

    if not (db_path and os.path.exists(os.path.join(db_path, "chroma.sqlite3"))):
        if os.path.exists(os.path.join(base_persist_path, "chroma.sqlite3")):
            db_path = base_persist_path
        else:
            cwd = os.getcwd()
            print(f"[-] Could not automatically locate 'chroma.sqlite3' at:")
            print(f"    - {configured_db_path}")
            print(f"    - {base_persist_path}")

            user_path = input(
                f"\n[?] Enter the absolute path to 'chroma.sqlite3' directory\n    (Press Enter for cwd: {cwd}): ").strip()

            if not user_path:
                db_path = cwd
            else:
                db_path = user_path.strip("\"'")

            if not os.path.exists(os.path.join(db_path, "chroma.sqlite3")):
                print(f"\n[-] Critical Error: 'chroma.sqlite3' not found in '{db_path}'. Exiting.")
                return

    sqlite_path = os.path.join(db_path, "chroma.sqlite3")
    print(f"\n[+] Database Path Resolved: {sqlite_path}")
    print(f"[+] Active Client: {type(client).__name__}")

    # Fetch collection list
    try:
        conn = sqlite3.connect(sqlite_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM collections ORDER BY name ASC")
        collections = [row[0] for row in cursor.fetchall()]
        conn.close()
    except sqlite3.Error as e:
        print(f"[-] SQLite error reading collections: {e}")
        return

    if not collections:
        print("[-] No collections found in database. Exiting.")
        return

    # -------------------------------------------------------------
    # PHASE 1: PRECHECK DIAGNOSTIC SCAN
    # -------------------------------------------------------------
    print(f"\n[*] Running diagnostic precheck across {len(collections)} collections...")

    broken_collections: List[Dict] = []
    healthy_count = 0

    for col_name in collections:
        is_broken, reason, sqlite_cnt, client_cnt = check_collection_health(client, db_path, col_name)

        if is_broken:
            broken_collections.append({
                "name": col_name,
                "reason": reason,
                "sqlite_count": sqlite_cnt,
                "client_count": client_cnt
            })
        else:
            healthy_count += 1

    # -------------------------------------------------------------
    # PHASE 2: REPORT & USER CONFIRMATION
    # -------------------------------------------------------------
    print(f"\n{'=' * 85}")
    print(f" DIAGNOSTIC PRECHECK SUMMARY")
    print(f"{'=' * 85}")
    print(f" Total Collections Scanned : {len(collections)}")
    print(f" Healthy Collections (>0)  : {healthy_count}")
    print(f" Flagged for Inspection    : {len(broken_collections)}")
    print(f"{'=' * 85}\n")

    if not broken_collections:
        print("[+] All collections are healthy, populated, and in sync! No recovery necessary.")
        return

    print("The following collections require recovery or inspection:\n")
    print(f" {'#':<3} | {'Collection Name':<35} | {'SQLite':<7} | {'Client':<7} | {'Status Reason':<30}")
    print(f" {'-' * 3}-+-{'-' * 35}-+-{'-' * 7}-+-{'-' * 7}-+-{'-' * 30}")

    for idx, item in enumerate(broken_collections, 1):
        client_display = str(item['client_count']) if item['client_count'] >= 0 else "ERR"
        print(
            f" {idx:<3} | {item['name']:<35} | {item['sqlite_count']:<7} | {client_display:<7} | {item['reason']:<30}")

    print(f"\n{'=' * 85}")
    confirm = input("\n[?] Do you want to proceed with recovering these collections? (y/N): ").strip().lower()

    if confirm not in ["y", "yes"]:
        print("[*] Restoration aborted by user. No changes were made.")
        return

    # -------------------------------------------------------------
    # PHASE 3: EXECUTE RESTORATION
    # -------------------------------------------------------------
    print(f"\n[*] Starting restoration process for {len(broken_collections)} collection(s)...\n")
    successful_recoveries = 0

    for item in broken_collections:
        col_name = item["name"]
        print(f"\n{'=' * 60}")
        print(f"[*] Recovering Collection: '{col_name}'")
        print(f"{'=' * 60}")

        try:
            success = recover_collection(
                client=client,
                db_path=db_path,
                collection_name=col_name,
                embedding_function=embedding_func,
            )

            if success:
                successful_recoveries += 1
                print(f"[+] Successfully rebuilt '{col_name}'.")
            else:
                print(f"[-] Failed recovery for '{col_name}'.")

        except Exception as e:
            print(f"[-] Error during recovery of '{col_name}': {e}")

    print(f"\n[+] Recovery Process Complete.")
    print(f"[+] Successfully Restored: {successful_recoveries} / {len(broken_collections)}")


if __name__ == "__main__":
    recover_agentforge_database(storage_id="default")