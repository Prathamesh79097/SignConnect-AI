
package com.signconnect.repository;

import java.util.List;
import java.util.Optional;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.stereotype.Repository;

import com.signconnect.entity.RecognitionHistory;

@Repository
public interface RecognitionHistoryRepository
        extends JpaRepository<RecognitionHistory, Long> {

    List<RecognitionHistory> findAllByUserIdOrderByCreatedAtDesc(Long userId);

    Optional<RecognitionHistory> findByRecognitionIdAndUserId(
            Long recognitionId,
            Long userId
    );

    List<RecognitionHistory> findAllByConversationIdAndUserIdOrderByCreatedAtDesc(
            Long conversationId,
            Long userId
    );
}
